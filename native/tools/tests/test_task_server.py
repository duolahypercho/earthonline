"""The operator, a worker, and a new process see the same board offline."""
from contextlib import closing
from http.client import HTTPConnection
import json
import re
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_tasks
import earth_perf_mcp as mcp
from earth_perf import store, task_server


class Server(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        http = task_server.server(self.home, 0, engine_tasks.context, engine_tasks.execute)
        self.handler = http.RequestHandlerClass
        self.port = http.server_port
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        threading.Thread(target=http.serve_forever, kwargs=dict(poll_interval=.03), daemon=True).start()
        self.headers = {"Content-Type": "application/json", "X-Earth-Task": "1"}

    def request(self, path, cmd=None, expected=200, headers=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            if cmd is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(cmd), self.headers if headers is None else headers)
            res = conn.getresponse()
            body = res.read()
            self.assertEqual(res.status, expected, body)
            return json.loads(body) if path != "/" else body

    def mcp(self, name, **args):
        with closing(store.connect(self.home)) as db:
            return mcp.call(db, self.home, "alice", name, args)

    def test_editor_pages_use_neutral_controls_and_text(self):
        inspector = Path(task_server.__file__).with_name("inspector.html")
        for page in [self.request("/").decode(), inspector.read_text()]:
            css = page.split("<style>", 1)[1].split("</style>", 1)[0]
            colors = re.findall(r"#([0-9a-fA-F]{3,8})\b", css)
            self.assertTrue(colors)
            for color in colors:
                width = 1 if len(color) <= 4 else 2
                channels = {color[i:i + width] for i in range(0, 3 * width, width)}
                self.assertEqual(len(channels), 1, color)

    def test_offline_agent_to_human_review(self):
        self.assertIn(b"Work queue", self.request("/"))
        row = self.request("/tasks", dict(op="add", id="CHECK", title="Check sky",
                                         goal="Compare poses", actor="lead"))
        self.assertEqual(self.mcp("earth_tasks", state="ready")["tasks"][0]["id"], "CHECK")
        claim = self.mcp("earth_task_update", op="claim", id="CHECK", seq=row["seq"], read_only=True)
        self.request("/tasks", dict(op="assign", id="CHECK", seq=row["seq"], actor="lead", assignee="B"), 409)
        self.assertEqual(self.request("/tasks")[0]["assignee"], "mcp-alice")
        self.mcp("earth_task_update", op="submit", id="CHECK", seq=claim["seq"], note="Frame 5")
        review = self.request("/tasks")[0]
        self.assertEqual(review["state"], "review")
        self.request("/tasks", dict(op="accept", id="CHECK", actor="lead", note="Matched", seq=review["seq"]))
        self.assertEqual(self.mcp("earth_tasks", id="CHECK")["task"]["state"], "accepted")
        self.assertEqual([e["action"] for e in self.request("/history/CHECK")],
                         ["add", "claim", "submit", "accept"])

    @unittest.skipUnless(shutil.which("chrome-headless-shell"), "needs chrome-headless-shell on PATH")
    def test_activity_stays_in_place_across_two_updates(self):
        for key in ("A", "B"):
            row = self.request("/tasks", dict(op="add", id=key, actor="leader", title=key, goal="Review"))
            row = self.request("/tasks", dict(op="claim", id=key, actor="worker", seq=row["seq"], read_only=True))
            for i in range(14):
                row = self.request("/tasks", dict(op="progress", id=key, actor="worker",
                                                  seq=row["seq"], note=f"Note {key}-{i}"))

        # This server and store belong only to the test. Exercise the delivered page
        # and real task updates without waiting for its normal refresh timer.
        script = b"""
        <script>
        async function checkActivity(){
          const events=$('events'), aside=events.parentElement
          const scroller=innerWidth>910?aside:document.scrollingElement
          const find=note=>[...events.querySelectorAll('article p')].find(p=>p.textContent===note)
          const wait=note=>new Promise(resolve=>{
            if(find(note))return resolve()
            const observer=new MutationObserver(()=>{
              if(find(note)){observer.disconnect();resolve()}
            })
            observer.observe(events,{childList:true,subtree:true})
          })
          const button=id=>[...$('rows').querySelectorAll('button')].find(b=>b.textContent===id)
          await wait('Note A-6')
          button('A').focus()
          const origin=scroller===aside?aside.getBoundingClientRect().top:0
          scroller.scrollTop+=find('Note A-6').getBoundingClientRect().top-origin-15
          const offset=find('Note A-6').getBoundingClientRect().top
          if(scroller.scrollTop<100)throw Error('History did not scroll')
          for(let i=0;i<2;i++){
            const note='New '+innerWidth+' '+i+' '+('wrapped '.repeat(i*14))
            await api('/tasks',{op:'progress',id:'A',actor:'worker',seq:all.find(r=>r.id==='A').seq,note:note.trim()})
            await sync(true)
            if(!find('Note A-6'))throw Error('History disappeared while loading')
            await wait(note.trim())
            if(Math.abs(find('Note A-6').getBoundingClientRect().top-offset)>1)throw Error('Reading position moved')
            if(document.activeElement!==button('A'))throw Error('Focus lost')
          }
          button('B').click()
          if(find('Note A-6'))throw Error('Old history visible in the new task')
          await wait('Note B-6')
          if(aside.scrollTop||aside.getBoundingClientRect().top < -1||find('Note A-6'))
            throw Error('Stale scroll or history')
          const fetchPage=window.fetch
          let fail
          window.fetch=()=>new Promise((_,reject)=>fail=reject)
          button('A').click()
          window.fetch=fetchPage
          button('B').click()
          await wait('Note B-6')
          fail(Error('Delayed failure from A'))
          await new Promise(resolve=>setTimeout(resolve,0))
          if(events.textContent.includes('History unavailable'))throw Error('Stale request failure')
        }
        checkActivity().then(()=>document.body.textContent='passed '+innerWidth,
                             e=>document.body.textContent='failed '+e.message)
        </script>"""
        self.run_board_script(script)

    @unittest.skipUnless(shutil.which("chrome-headless-shell"), "needs chrome-headless-shell on PATH")
    def test_keyboard_reaches_actions_and_follows_reordered_rows(self):
        for key in ("A", "B", *(f"ROW-{i}" for i in range(24))):
            goal = "Check each step. " * 80 if key in ("A", "B") else "Check"
            self.request("/tasks", dict(op="add", id=key, actor="leader", title=key, goal=goal))
        self.run_board_script(b"""
        <script>
        async function checkKeyboard(){
          const id=innerWidth>910?'A':'B'
          const row=()=>$('rows').querySelector('[data-focus="task/'+id+'"]')
          const action=()=>$('choices').querySelector('button')
          const check=(control,step)=>{
            if(!control||document.activeElement!==control)throw Error('Focus lost at '+step)
            const rect=control.getBoundingClientRect()
            for(const y of [rect.top+1,rect.bottom-1]){
              if(!control.contains(document.elementFromPoint(rect.left+rect.width/2,y)))
                throw Error('Focus obscured at '+step)
            }
          }
          if(!row())await new Promise(resolve=>{
            const observer=new MutationObserver(()=>{if(row()){observer.disconnect();resolve()}})
            observer.observe($('rows'),{childList:true})
          })
          row().focus()
          row().scrollIntoView({block:'center'})
          check(row(),'start')
          // Keyboard activation and assistive technology generate a click with zero detail.
          row().click()
          check(action(),'open')
          if(action().textContent!=='Claim'||current!==id)throw Error('Wrong task or action')
          action().dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}))
          check(row(),'Escape')
          const original=row().closest('tr').rowIndex
          await api('/tasks',{op:'assign',id,actor:'leader',assignee:'worker',seq:all.find(t=>t.id===id).seq})
          await sync(true)
          if(original<20||row().closest('tr').rowIndex!==1)throw Error('Task did not move')
          check(row(),'new sort order')
          row().click()
          check(action(),'reopen')
          $('choices').querySelector('[aria-keyshortcuts="Escape"]').click()
          check(row(),'return button')
          row().dispatchEvent(new MouseEvent('click',{bubbles:true,detail:1}))
          check(row(),'pointer selection')
        }
        checkKeyboard().then(()=>document.body.textContent='passed '+innerWidth,
                             e=>document.body.textContent='failed '+e.message)
        </script>""")

    def run_board_script(self, script):
        reply = self.handler.reply
        self.handler.reply = lambda handler, value, code=200: reply(
            handler, value + script if isinstance(value, bytes) else value, code)
        for width in (1160, 820):
            with self.subTest(width=width):
                result = subprocess.run([
                    "chrome-headless-shell", "--disable-gpu", "--dump-dom", f"--window-size={width},640",
                    "--virtual-time-budget=3000", f"--user-data-dir={self.home / 'browser'}",
                    f"http://127.0.0.1:{self.port}/#A"
                ], timeout=15, capture_output=True, text=True, check=True)
                self.assertIn(f"<body>passed {width}</body>", result.stdout[-500:])

    def test_foreign_origin_and_path_rejected(self):
        cmd = dict(op="add", id="A", actor="reader", title="x", goal="y")
        for headers in [{}, dict(self.headers, Origin="https://example.org"), dict(self.headers, Host="bad")]:
            self.request("/tasks", cmd, 403, headers)
        self.request("/tasks", dict(cmd, layer="/etc/hosts"), 409)
        self.assertEqual(self.request("/tasks"), [])
