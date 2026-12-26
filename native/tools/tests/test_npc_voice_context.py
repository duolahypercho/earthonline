"""The native simulation and the voice demo use different names for dialogue fields."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import npc_voice_worker as voice


class DialogueContext(unittest.TestCase):
    def test_simulation_turn_reaches_model(self):
        context = dict(
            occupation="office_worker", topic="witness_gossip", relationship="neighbor",
            partner_last_line="Did you see what happened?", street_context="plaza",
            recent_memory="witnessed_sidewalk_shove", weather="rain",
        )
        with patch.object(voice.urllib.request, "urlopen", side_effect=TimeoutError("offline")) as send:
            answer = voice.maybe_rewrite_with_slm(
                "I just got here.", context, "http://127.0.0.1:8088", "local", 1.0
            )
        prompt = json.loads(send.call_args.args[0].data)["messages"][1]["content"]
        for value in context.values():
            self.assertIn(value, prompt)
        self.assertFalse(answer["llm_used"])
        self.assertEqual(answer["text"], "I just got here.")

    def test_demo_field_precedence_and_retry(self):
        context = dict(speaker_role="clerk", occupation="unknown", location="market",
                       previous_line="Is anyone here?", partner_last_line="older line")
        prompt = voice._build_slm_user_prompt("Yes.", context, None, False)
        self.assertIn("clerk", prompt)
        self.assertIn("market", prompt)
        self.assertIn("Is anyone here?", prompt)
        self.assertNotIn("older line", prompt)
        retry = voice._build_slm_user_prompt("Yes.", context, None, False, include_prev=False)
        self.assertNotIn("Is anyone here?", retry)

    def test_authored_line_skips_rewrite(self):
        with patch.object(voice.urllib.request, "urlopen") as send:
            answer = voice.maybe_rewrite_with_slm(
                "Let's go.", None, "http://127.0.0.1:8088", "local", 1.0
            )
        send.assert_not_called()
        self.assertEqual(answer["text"], "Let's go.")

    def test_voice_conditioning_respects_zero_id_and_persona_changes(self):
        # Exercise the exact request sent to the model without loading weights.
        synth = voice.MlxNeuralSynthesizer.__new__(voice.MlxNeuralSynthesizer)
        synth.np = None
        synth._citizen_instruct_cache = {}

        def arguments(cid, persona):
            with patch.object(synth, "_generate_once", return_value=(None, 24000)) as model:
                synth.synthesize("Morning.", dict(citizen_id=cid, persona=persona, emotion="calm"))
            _, instruct, _, _, seed = model.call_args.args
            return instruct, seed

        zero = arguments(0, "quiet voice")
        one = arguments(1, "quiet voice")
        self.assertNotEqual(zero[1], one[1])
        other = arguments(0, "bright voice")
        self.assertIn("bright voice", other[0])
        self.assertEqual(other[1], zero[1])
        self.assertEqual(arguments(0, "quiet voice"), zero)
