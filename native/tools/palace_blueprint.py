#!/usr/bin/env python3
"""Draw the Palace exhibition hall plates. Requires reportlab and pypdfium2.

Run from the repository root with python3 native/tools/palace_blueprint.py.
The city's bundled OSM files supply the small site map. No downloaded
pictures, artwork or font files are needed. Dimensions are in metres,
sheet space in mm. The event plan is an interpretation of the same
radial geometry as eo-landmarks/src/palace/hall.rs.
"""
import argparse
import gzip
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[2]
W, H = 841, 594
BG, PALE, FRAME, BLUE = '#072644', '#e4f4fa', '#92cadd', '#275776'
GRID, HALO, INK = '#0d3050', '#104363', '#071d34'
GOLD, CORAL = '#ffd289', '#f99680'
TEAL, AQUA = '#5de2d6', '#83cfee'
SANS, BOLD, SERIF, MONO = 'Helvetica', 'Helvetica-Bold', 'Times-Roman', 'Courier-Bold'
SOURCES = [
    ('01', 'Venue operator  /  Master floor plan, ground floor and mezzanine, 2025, pp. 1–4',
     'https://palaceoffinearts.com/wp-content/uploads/sites/4/2025/04/PFA-Master-Floorplan.pdf'),
    ('02', 'SF Recreation & Park  /  Engineering + Use Study, 2013, PDF pp. 11, 21, 48, 53, 59–62',
     'https://sfrecpark.org/DocumentCenter/View/14769/131121-FINAL-Phase-I-Report'),
    ('03', 'Venue operator  /  Exhibition Center, published ceiling and opening sizes, p. 4',
     'https://npu.co/wp-content/uploads/2023/10/Palace-of-Fine-Arts-Venue-Presentation.pdf#page=4'),
    ('04', '© OpenStreetMap contributors  /  ODbL   ·   Hall way 288371302 and lagoon relation 7471537',
     'https://www.openstreetmap.org/copyright'),
]
RI, RO = 114.07, 156.74
RM = (RI + RO) / 2
SOUTH, NORTH = 28.1, -61.
YAW = math.degrees(math.atan2(-7., 43.7))


def xy(p, angle, d):
    a = math.radians(angle)
    return p[0] + d*math.cos(a), p[1] + d*math.sin(a)


def between(p, q, t):
    return p[0] + (q[0]-p[0])*t, p[1] + (q[1]-p[1])*t


def line(points, color=PALE, weight=.3, fill=None, close=False, dash=None, clip=False):
    path = c.beginPath()
    for i, (x, y) in enumerate(points):
        (path.moveTo if not i else path.lineTo)(x, H-y)
    if close or fill or clip:
        path.close()
    if clip:
        c.clipPath(path, stroke=0, fill=0)
        return
    if color:
        c.setLineWidth(weight)
        c.setStrokeColor(HexColor(color))
    if fill:
        c.setFillColor(HexColor(fill))
    if dash:
        c.setDash(dash)
    c.drawPath(path, stroke=int(bool(color)), fill=int(bool(fill)))
    if dash:
        c.setDash([])


def box(x, y, w, h, color=FRAME, weight=.28, fill=None, clip=False):
    line([(x,y),(x+w,y),(x+w,y+h),(x,y+h)], color, weight, fill, True, clip=clip)


def arc(p, r, a, b, n=24):
    return [xy(p, a+(b-a)*i/n, r) for i in range(n+1)]


def circle(p, r, color=PALE, weight=.3, fill=None):
    if color:
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(weight)
    if fill:
        c.setFillColor(HexColor(fill))
    c.circle(p[0], H-p[1], r, stroke=int(bool(color)), fill=int(bool(fill)))


def text(x, y, s, size=4, color=PALE, font=SANS, align='left', angle=0, bg=None, pad=1.3):
    c.saveState()
    c.translate(x, H-y)
    c.rotate(-angle)
    c.setFont(font, size)
    width = stringWidth(s, font, size)
    left = -width * {'center':.5, 'left':0, 'right':1}[align]
    if bg:
        c.setFillColor(HexColor(bg))
        c.rect(left-pad, -size*.55-pad*.44, width+2*pad, size*1.10+pad*.88, stroke=0, fill=1)
    c.setFillColor(HexColor(color))
    c.drawString(left, -size*.34, s)
    c.restoreState()


def hatch(points, gap=2.4, color=BLUE, width=.19, reverse=False):
    xx, yy = zip(*points)
    height = max(yy)-min(yy)
    c.saveState()
    line(points, clip=True)
    for i in range(int((max(xx)-min(xx)+height)/gap)+2):
        x = min(xx)-height+i*gap
        a, b = min(yy), max(yy)
        line([(x, b if reverse else a), (x+height, a if reverse else b)], color, width)
    c.restoreState()


def dim(p, q, label, offset, color=AQUA, size=3.8):
    a = math.degrees(math.atan2(q[1]-p[1], q[0]-p[0]))
    op = a+90
    end = offset+math.copysign(2.7, offset)
    ends = [xy(v, op, offset) for v in (p,q)]
    for v, w in zip((p, q), ends):
        line([v, xy(v,op,end)], color,.21)
        line([xy(w,a-50,-2.1),xy(w,a-50,2.1)], color,.52)
    line(ends,color,.28)
    text(*between(*ends,.5), label, size, color, MONO, 'center', (a+90)%180-90, BG)


def marker(p, s, color=GOLD, r=4.3):
    circle(p, r, color, .45, BG)
    text(*p, s, r*1.04, color, BOLD, 'center')


def arrow(points, color=GOLD, weight=.68, dotted=False):
    line(points, color, weight, dash=[2.8,1.6] if dotted else None)
    tip, q = points[-1], points[-2]
    a = math.degrees(math.atan2(q[1]-tip[1], q[0]-tip[0]))
    line([xy(tip,a-22,4.15),tip,xy(tip,a+22,4.15)],color,.4, color)


def scale_bar(x,y,n,dist,intervals):
    unit=dist*1000/n
    for k in range(intervals):
        box(x+k*unit,y,unit,2.5,FRAME,.22, FRAME if k%2==0 else BG)
        text(x+k*unit,y+6.4,str(k*dist),3.4,FRAME,MONO,'center')
    text(x+intervals*unit,y+6.4,f'{intervals*dist} m',3.4,FRAME,MONO,'center')


def north(x, y, angle):
    p = (x,y)
    tip = xy(p, angle, 11)
    circle(p,7.5,BLUE)
    for sign in [-1,1]:
        line([tip,xy(p,angle+sign*147,5),p],FRAME,.37,PALE if sign<0 else BG)
    text(*xy(p,angle,16),'N',4.4,PALE,BOLD,'center')


def title(x,y,number,s,caption):
    text(x,y,number,5.1,TEAL,MONO)
    text(x+14,y,s,7.2,PALE,BOLD)
    text(x+14,y+8.5,caption,3.85,FRAME,MONO)


def page(index,head,caption):
    c.setPageSize((W*mm,H*mm))
    c.scale(mm,mm)
    c.setLineCap(1)
    c.setLineJoin(1)
    c.setFillColor(HexColor(BG))
    c.rect(0,0,W,H,fill=1,stroke=0)
    for x in range(20,831,10):
        line([(x,54),(x,554)], GRID,.14)
    for y in range(64,554,10):
        line([(10,y),(831,y)], GRID,.14)
    for x in range(30,831,50):
        for y in range(74,554,50):
            line([(x-1.2,y),(x+1.2,y)],BLUE,.19)
            line([(x,y-1.2),(x,y+1.2)],BLUE,.19)
    box(7.5,7.5,826,579,FRAME,.25)
    box(10,10,821,574,FRAME,.68)
    for y in (54,554):
        line([(10,y),(831,y)], FRAME,.56)
    for x in [294,721,777]:
        line([(x,10),(x,54)],FRAME,.32)
    text(22,20,'SAN FRANCISCO    /    CALIFORNIA                                   3601 LYON STREET',3.9,TEAL,MONO)
    text(21,38,'Palace of Fine Arts',17.1,PALE,SERIF)
    text(307,22,'EXHIBITION CENTER    /    ARCHITECTURAL STUDY',4.7,FRAME,MONO)
    text(307,38,head,11,PALE,BOLD)
    text(706,38,caption,4.8,GOLD,MONO,'right')
    # Rotunda device.
    for i in [0,1,2]:
        line(arc((749,31),11+i*.75,198,342),FRAME,.4)
    for x in [736,740,747,751,758,762]:
        box(x-1,31,2,12,FRAME,.34)
        line([(x-1.6,32),(x+1.6,32)],PALE,.5)
    for x in [743.5,754.5]:
        line(arc((x,37.5),2.8,180,360),FRAME,.33)
    for y in [27,30,43,44.4]:
        line([(733,y),(765,y)],PALE,.55 if y in [27,43] else .34)
    text(804,22,'SHEET   /   02',4,FRAME,MONO,'center')
    text(804,38,f'A–0{index}',11.4,PALE,BOLD,'center')
    for x in (262,634):
        line([(x,554),(x,584)],FRAME,.3)
    text(22,564,'EARTH ONLINE    /    PALACE STUDY',4.7,TEAL,MONO)
    text(22,574,'A1 landscape    ·    841 × 594 mm    ·    Print at 100%',4.05,PALE)
    text(275,564,'DIMENSIONS    /    DESIGN STATUS',4.2,FRAME,MONO)
    text(275,574,'Published dimensions carry source numbers. Layouts, routes and dimensions marked ~ are interpretations.',4.3)
    text(647,564,'REFERENCE DRAWING ONLY',4.25,GOLD,MONO)
    text(647,574,'For visualization. Unsuitable for construction or egress planning.',3.95,PALE)


class Plan:
    """Radial plan with positive angles toward the south pavilion."""
    def __init__(self, centre, factor, rotation):
        self.centre = centre
        self.k = factor
        self.rot = rotation

    def at(self, t, r):
        return xy(self.centre, -90-self.rot-t, self.k*r)

    def arc(self,t,u,r):
        n=max(3,math.ceil(abs(t-u)*1.8))
        return [self.at(t+(u-t)*j/n,r) for j in range(n+1)]

    def area(self,t,u,low,high,fill=HALO,color=PALE,weight=.45,hatches=False):
        points = self.arc(t,u,high)+self.arc(u,t,low)
        line(points,color,weight,fill,True)
        if hatches:
            hatch(points,2.3,BLUE,.22,True)
        return points

    def label(self,t,r,s,size=4,color=PALE,font=BOLD,angle=True,bg=None):
        text(*self.at(t,r),s,size,color,font,'center',-self.rot-t if angle else 0,bg)

    def radial(self,t,low,high,color=FRAME,weight=.3,dash=None):
        line([self.at(t,low),self.at(t,high)],color,weight,dash=dash)

    def entry(self,t,r,w,outside=False):
        # Two leaves with their hinge centres at the spring points.
        d=math.degrees(.5*w/r)
        line(self.arc(t-d,t+d,r), HALO,1.8)
        for side in [-1,1]:
            a=self.at(t+side*d,r)
            b=self.at(t+side*d,r+(.5*w if outside else -.5*w))
            line([a,b],PALE,.53)
            mid=self.at(t,r)
            angle=lambda v:math.degrees(math.atan2(v[1]-a[1],v[0]-a[0]))
            u=angle(mid)
            v=angle(b)
            line(arc(a,self.k*w*.5,u,u+(v-u+180)%360-180,14),FRAME,.27)



def steps(p,t,u,a,b,n=18):
    p.area(t,u,a,b,INK,PALE,.32)
    for i in range(1,n):
        p.radial(t+(u-t)*i/n,a,b,FRAME,.24)
    arrow([p.at(t,(a+b)*.5),p.at(u,(a+b)*.5)],TEAL,.45)


def service(p,t,u,a,b,n):
    p.area(t,u,a,b,INK,FRAME,.47,True)
    for i in range(1,n):
        p.radial(t+(u-t)*i/n,a,b,FRAME,.4)


def wall_grid(p,t,u):
    p.area(t,u,RI,RO,'#103c58',PALE,.95)
    for r in (RI+.36,RO-.36):
        line(p.arc(t,u,r),PALE,.33)
    for r in (RI+1.3,RM,RO-1.3):
        line(p.arc(t,u,r),BLUE,.25,dash=[2.8,1])
    pitch=math.degrees(11.5824/RM)
    for i in range(-12,6):
        a=(i+.5)*pitch
        if not u<a<t:
            continue
        p.radial(a,RI,RO,'#477697',.28,[3.4,1.7])
        for r in (RI+.84,RO-.84):
            p.area(a-.24,a+.24,r-.52,r+.52,PALE,PALE,.28)
        p.radial(a,RO+1,RO+3.8,FRAME,.25)
        circle(p.at(a,RO+4.3),.66,FRAME,.32,BG)


def circle_rooms(p,upper):
    centre=p.at(-10.22,136.26)
    radius=8.9*p.k
    circle(centre,radius,PALE,.72,HALO)
    circle(centre,radius-1.15,FRAME,.33)
    if not upper:
        p.radial(-10.22,127.56,144.96,PALE,.52)
        for t,s in [(-8.32,'BR 1'),(-12.08,'BR 2')]:
            p.label(t,136.26,s,4.0)
        for t in (-8.5,-11.9):
            p.entry(t,128.48,1.7)
    else:
        for j in range(12):
            circle(xy(centre,j*30,radius-2),.57,FRAME,.28,TEAL)
        p.label(-10.22,135.3,'M1',6.4)
        p.label(-10.22,132.8,'ROUND DECK',3.2,TEAL,MONO)
    a=-10.22
    p.area(a+.53,a-.53,139.3,144.8,INK,FRAME,.4)
    for i in range(14):
        line(p.arc(a+.53,a-.53,139.4+i*.38),FRAME,.28)
    arrow([p.at(a,139.4),p.at(a,144.65)],TEAL,.38)


def ground_rooms(p):
    service(p,SOUTH,16.9,148.5,RO-.35,4)
    p.label(22.6,151.7,'SERVICE',4.1,FRAME,MONO,bg=INK)
    for j in range(3):
        a=119+j*5.4
        p.area(SOUTH,26.05,a,a+5.4)
        p.area(26.14,25.93,a+.6,a+1.8,HALO,None)
    p.label(24.4,120.3,'GREEN ROOMS',3.4,FRAME,MONO,bg=HALO)
    p.area(7.65,4.1,150,156.34,HALO,FRAME,.5)
    p.radial(5.6,150,156.34)
    line(p.arc(5.6,4.1,152.5),FRAME,.3)
    service(p,-6.6,-10.9,150.55,RO-.35,1)
    service(p,-10.9,-17.9,150.55,RO-.35,3)
    for i in range(10):
        p.radial(-11.45-.62*i,153.95,RO-.4,FRAME,.24)
    p.label(-8.7,153.3,'PREP',3.8,PALE,MONO,bg=INK)
    p.label(-14.35,153.3,'WC',3.8,PALE,MONO,bg=INK)
    circle_rooms(p,False)
    for i in range(2):
        a=126.2+10.12*i
        p.area(-15.18,-21.84,a,a+10.12)
        p.label(-18.5,a+5.2,f'BR {4-i}',4.5)
        p.entry(-19.4,a,1.75)
        p.area(-15.27,-15.1,a+2,a+3.6,HALO,None)
    service(p,-21.5,-40.4,149,RO-.38,5)
    service(p,-23.3,-38.8,136.8,143,6)
    service(p,-23.3,-38.8,143,146.8,9)
    p.label(-31.55,141.8,'STAFF OFFICES',4.2,FRAME,MONO,bg=INK)
    p.label(-30,152.7,'PALACE GAMES',4.2,FRAME,MONO,bg=INK)
    service(p,-7.1,-12.1,RI+.35,118,1)
    p.area(-12.1,-24.8,RI+.35,118,INK,FRAME,.4)
    p.label(-18.35,116.2,'BACK OF HOUSE',3.55,FRAME,MONO)
    service(p,-26.25,-33.8,RI+.35,116.75,4)
    service(p,-35.1,-46.75,RI+.35,116.7,5)
    service(p,-40.4,-46.4,150,RO-.38,3)
    p.area(-40.4,-46.4,139.5,150)
    p.entry(-44,139.5,1.85)
    p.label(-43.4,144.88,'BR 5',4.75)
    p.area(-38.1,-48.2,116.7,126)
    p.entry(-43,126,2.1,True)
    p.label(-43,121.4,'BR 6',4.75)
    p.area(-46.4,-54.5,139.5,RO-.38)
    p.area(-54.5,-56.8,142,RO-.38)
    p.area(-54.62,-54.35,142.05,RO-.45,HALO,None)
    p.label(-52.25,147.3,'BR 7',4.75)
    steps(p,-48.1,-44.6,136.3,139.3,28)
    p.area(-55.3,-59.2,RI+.34,RO-.38,INK,FRAME,.37)
    p.area(-55.3,-59.2,120.5,148.1,HALO,FRAME,.32)
    for t in (-59.2,-57.9):
        service(p,t,t-1.3,RI+.42,121,1)
        service(p,t,t-1.3,147.5,RO-.38,1)
    for r in (115.6,120,124,128,134,139,143,147,151):
        circle(p.at(-59.2,r),.64,FRAME,.18,PALE)
    # The operator's small theatre is separate from the southern Palace Theatre.
    for i in range(8):
        r=116.3+i*1.15
        for j in range(10-i//3):
            t=-50.25-j*.46
            p.area(t,t-.27,r,r+.6,'#347a89',FRAME,.2)
    p.label(-53,127.8,'THEATER',4.35)
    for t in [26,-26,-35,-47,-56]:
        p.entry(t,RI,2.44)
    for t in (20,5,-4,-20,-40,-50):
        p.entry(t,RO,2.44,True)
    for t in (0,-4.33):
        p.entry(t,RI,2.75)
    p.entry(4.33,RI,6.40)
    p.entry(0,RO,7.32,True)
    for r in (128,132,136,140):
        p.radial(NORTH,r-1.24,r+1.24,HALO,1.72)
        for side in (-1,1):
            a=p.at(NORTH,r+side*1.22)
            line([a,p.at(NORTH-.53,r+side*1.22)],FRAME,.35)
    # Optional seating and stage in the south hall match the 3D exhibition.
    p.area(25.55,23.45,RM-12.5,RM+12.5,BLUE,TEAL,.41)
    p.radial(25.3,RM-8,RM+8,TEAL,.86)
    text(*p.at(24.33,RM),'STAGE',3.25,PALE,BOLD,'center',90-24.33-p.rot)
    for row in range(7):
        t=20.6-row*.49
        for side in (-1,1):
            for j in range(12):
                r=RM+side*(2.35+j*.62)
                p.area(t+.1,t-.1,r-.24,r+.24,'#347a89',FRAME,.2)
    text(*p.at(15.15,RM),'HANGAR PAVILION',6,PALE,BOLD,'center',90-15.15-p.rot)
    p.label(5.5,136.28,'ATRIUM',7.2)
    p.label(5.5,133.24,'ENTRY HALL',4.25,FRAME,MONO)
    for i,(t,r) in enumerate([(-7.87,120.4),(-28.7,125.9),(-43.25,130.85)]):
        p.label(t,r,f'BROADWAY  0{i+1}',4.25,TEAL,MONO)
    # The axial arch faces the middle doors. Turn along the apron before entering.
    arrow([p.at(0,99.55)]+p.arc(0,4.33,107.5)+[p.at(4.33,124.35)],GOLD,.83,True)
    arrow(p.arc(4.33,16.8,124.35)+[p.at(16.8,RM)]+p.arc(16.8,22.5,RM),GOLD,.72,True)
    arrow(p.arc(4.33,-15,124.35),GOLD,.72,True)
    arrow(p.arc(-15,-21.7,124.35)+[p.at(-24,130)]+p.arc(-24,-33,130),GOLD,.72,True)
    arrow([p.at(-33,130),p.at(-36,133.9)]+p.arc(-36,-58,133.9),GOLD,.72,True)
    arrow([p.at(0,165),p.at(0,145)],CORAL,.76,True)
    p.label(0,166.6,'LOADING  /  WEST',4.3,CORAL,MONO,bg=BG)
    marker(p.at(4.33,109),'1',GOLD,3.4)
    p.label(5.78,102.7,'PUBLIC ENTRANCE',5,GOLD,BOLD,bg=BG)
    p.label(5.78,100.1,'EAST   /   ROTUNDA',4.2,FRAME,MONO)
    p.label(-65.2,133.9,'BUSINESS ENTRANCE',4.5,GOLD,BOLD,bg=BG)
    text(*p.at(SOUTH+3.6,135.3),'PALACE THEATRE BEYOND',4.2,FRAME,MONO,'center',90-SOUTH-p.rot,BG)


def locator():
    title(23,373,'02','Public approach','1:1,500   /   LYON STREET TO THE EAST DOORS    [01, 04]')
    k=1/1.5
    def at(x,z):
        return 177-(z+2755.5)*k,460+(x+2552.1)*k
    def draw_coords(seq):
        return [at(x,z) for x,z in zip(seq[::2],seq[1::2])]
    root=ROOT/'public/data/sf'
    with gzip.open(root/'sf-city.json.gz') as f:
        city=json.load(f)
    with gzip.open(root/'sf-lots-parks.json.gz') as f:
        parks=json.load(f)
    c.saveState()
    box(22,390,315,155,clip=True)
    park=next(g for g in parks['greens'] if g['id']=='w69422745')
    line(draw_coords(park['polygon']),BLUE,.24,'#0c3652')
    lagoon=next(g for g in parks['water'] if g['id']=='r7471537')
    pts=draw_coords(lagoon['polygon'])
    line(pts,AQUA,.45,HALO)
    hatch(pts,1.6,BLUE,.22)
    for poly in lagoon['holes']:
        line(draw_coords(poly),AQUA,.31,'#0c3652')
    ways={}
    for road in city['detailRoads']:
        pts=draw_coords(road['points'])
        if not any(16<x<345 and 380<y<550 for x,y in pts):
            continue
        ways[road['id']]=pts
        width={'footway':1.25,'service':2.3}.get(road['highway'],4.8)
        line(pts,BLUE,width+.48)
        line(pts,GRID if width>2 else '#3b6c83',width)
    for b in city['detailBuildings']:
        if b['id'] in (288371302,288371295,288371306,288371310,288371313,288371314):
            poly=draw_coords(b['points'])
            line(poly,PALE,.39,BLUE)
            hatch(poly,2.1,FRAME,.17)
    yaw=math.radians(YAW)
    loc=Plan(at(-2552.1+61.6*math.cos(yaw),-2755.5+61.6*math.sin(yaw)),k,-YAW)
    loc.area(SOUTH,NORTH,RI,RO,'#126776',TEAL,.59)
    for i in range(-12,6):
        loc.radial((i+.5)*math.degrees(11.5824/RM),RI,RO,TEAL,.19)
    loc.label(-21,RM,'EXHIBITION CENTER',4.3,PALE,BOLD,bg='#126776')
    loc.label(45,RM,'THEATRE',3.65,PALE,MONO,bg=BG)
    # The public walk turns south from the forecourt to the offset main portal.
    path=ways[68680474]+ways[32774728][-2:]+ways[32774720][-2::-1]
    line(path,GOLD,.77)
    line(ways[32774716]+ways[515414907]+[path[-1]],GOLD,.74,dash=[2.8,1.6])
    arrow([path[-1]]+loc.arc(0,4.33,107.5)+[loc.at(4.33,RI+1)],GOLD,.77)
    marker(loc.at(4.33,RI+7.6),'1',GOLD,3.1)
    text(174,510,'L  A  G  O  O  N',5.4,AQUA,SERIF,'center',-9,HALO)
    line([(177,460),(158,480),(137,480)],FRAME,.32)
    text(135,480,'Rotunda',4.2,PALE,BOLD,'right',bg=BG)
    text(295,462,'Lyon St',4.5,GOLD,BOLD,bg=BG)
    line([(292,462),(279,471)],GOLD,.34)
    north(307,406,0)
    scale_bar(30,532,1500,25,3)
    c.restoreState()
    box(22,390,315,155,BLUE,.33)


def ground():
    page(1,'Ground floor & site','PLAN    /    ARRIVAL')
    title(23,71,'01','Exhibition Center','1:300   /   GROUND FLOOR    [01, 02, 04]')
    scale_bar(24,92,300,5,5)
    p=Plan((420.5,606),1000/300,16.45)
    north(782,85,-p.rot-YAW)
    wall_grid(p,SOUTH,NORTH)
    ground_rooms(p)
    # Radial section and the two different plan dimensions.
    t=12.25
    p.radial(t,106,163,TEAL,.44,[5,1.7,.6,1.7])
    for r in [106,163]:
        marker(p.at(t,r),'A',TEAL)
    line(p.arc(-4,-61,162.2),AQUA,.28)
    for t in [-4,-61]:
        p.radial(t,157.8,163.3,AQUA,.29)
    p.label(-28,162.2,'~155.9 m  /  WEST ARC BETWEEN TICKS',3.9,AQUA,MONO,bg=BG)
    dim(p.at(SOUTH,RI),p.at(SOUTH,RO),'~42.67 m    /    SHELL',-10)
    line(p.arc(SOUTH,-61,108),BLUE,.29,dash=[3,1.2])
    p.label(-18.8,107.6,'EAST    /    COLONNADE WALK',3.85,AQUA,MONO,bg=BG)
    for t in [-10.22,-18.58,-43.4]:
        marker(p.at(t,148.45 if t<-40 else 147.8),'M',TEAL,2.98)
    # Internal key, aligned with the arch of the plan.
    for x,a,s in [(245,'01','Arrival'),(371,'02','Breakout rooms'),(501,'03','Upper level')]:
        text(x,319,a,4.3,TEAL,MONO)
        text(x+13,319,s,5.65,PALE,BOLD)
    for x,lines in [
        (245,['From the rotunda, turn left along','the apron, then right through the','open doors into the Atrium.']),
        (371,['BR 1–7 mark the meeting rooms.','The circular pair supports M1,','the first mezzanine.']),
        (501,['See A–02 for the radial frame,','upper decks and a detail of the','door lattice facing the park.'])]:
        for i,s in enumerate(lines):
            text(x+13,330+i*7.25,s,4.5,FRAME)
    line([(10,358),(831,358)],FRAME,.44)
    locator()
    line([(348,358),(348,554)],FRAME,.31)
    title(362,373,'03','Plan key','ROOMS, ACCESS AND RADIAL SETTING')
    for j,(s,col,mode) in enumerate([('Suggested visitor route',GOLD,0),('Loading access',CORAL,0),
                                     ('Staff or service area',FRAME,1),('Mezzanine above',TEAL,2),
                                     ('Overhead frame line',FRAME,3),('Section on sheet A–02',TEAL,4)]):
        x=364+(j%2)*111
        y=400+13*(j//2)
        if mode==0:
            arrow([(x,y),(x+13,y)],col,.68,True)
        elif mode==1:
            pts=[(x,y-2.6),(x+13,y-2.6),(x+13,y+2.6),(x,y+2.6)]
            line(pts,FRAME,.34,INK)
            hatch(pts,2.3,BLUE,.22,True)
        elif mode==3:
            line([(x,y),(x+13,y)],col,.28,dash=[3.4,1.7])
        else:
            marker((x+6.5,y),'A' if mode==4 else 'M',col,3.2)
        text(x+19,y,s,4.4,PALE)
    for x,a,s in [(364,'~89.1°','EVENT ARC'),(435,'~210.6 m','CENTRE ARC'),(506,'~135.4 m','MID-RADIUS')]:
        text(x,446,a,6.65,TEAL,MONO)
        text(x,455,s,3.7,FRAME,MONO)
    title(590,373,'04','Openings','SIZE PAIRS IN METRES   /   INTERPRETED AS H × W   [03]')
    for y,name,imperial,metric in [(399,'Main entrance',"""10' 9" × 21'""",'3.28 × 6.40 m'),(414,'Side entrance',"8' × 8'",'2.44 × 2.44 m'),(429,'Loading doors',"13' × 24'",'3.96 × 7.32 m')]:
        line([(590,y+7),(819,y+7)],BLUE,.25)
        text(590,y,name,4.7,PALE,BOLD)
        text(694,y,imperial,4.7,AQUA,MONO)
        text(814,y,metric,4.7,PALE,MONO,'right')
    text(590,448,'Door leaves and movement arrows are diagrammatic.',4.35,FRAME)
    text(590,456,'The stage and seats show one possible event layout.',4.35,FRAME)
    line([(348,468),(831,468)],FRAME,.3)
    title(362,482,'05','Drawing references','SELECT A REFERENCE TO OPEN ITS SOURCE')
    for k,(i,name,url) in enumerate(SOURCES):
        y=503+11.3*k
        text(362,y,f'[{i}]',4.2,GOLD,MONO)
        text(380,y,name,4.5,PALE)
        text(814,y,('palaceoffinearts.com','sfrecpark.org','npu.co','openstreetmap.org')[k],4.35,TEAL,MONO,'right')
        c.linkURL(url,(358,H-y-4.5,818,H-y+4.5),relative=1,thickness=0)



PIN=134.5*.3048/2
EAVE=37*.3048
RIDGE=47.25*.3048
PEAK=55*.3048
WALL=(RO-RI)*.5


def half_frame(side):
    # Measured pin elevations [02]. Taper, panel count and knee are model geometry.
    outer=[(side*PIN,.5)]
    inner=list(outer)
    for j in range(1,7):
        f=j/6
        outer.append((side*PIN,.5+(EAVE-.61)*f))
        inner.append((side*(PIN-2.24*f),.5+7.9*f))
    for j in range(9,-1,-1):
        f=j/10
        outer.append((side*PIN*f,RIDGE-(RIDGE-EAVE+.11)*f))
        inner.append((side*(PIN-2.24)*f,RIDGE-(RIDGE-8.4)*f))
    return outer,inner


def draw_frame(at,w):
    for side in [-1,1]:
        a,b=half_frame(side)
        outer=[at(*p) for p in a]
        inner=[at(*p) for p in b]
        def member(x,y,width):
            line([x,y],PALE,width*w)
            line([x,y],HALO,width*.4*w)
        for i in range(1,len(outer)-1):
            member(outer[i],inner[i],1.13)
            if i>1:
                member(inner[i-1],outer[i],1.1)
        for pts in [outer,inner]:
            for i in range(len(pts)-1):
                member(pts[i],pts[i+1],1.95)
            for v in pts[1:-1]:
                circle(v,w*1.07,PALE,.28*w,FRAME)
                circle(v,w*.45,None,0,BG)
        for i in [0,-1]:
            v=outer[i]
            circle(v,w*1.95,PALE,.48*w,BG)
            circle(v,w*1.08,TEAL,.34*w,BLUE)


def figure(at,x,h):
    circle(at(x,h-.12),1.13,None,0,FRAME)
    line([at(x-.07,h-.2),at(x+.06,h-.2),at(x+.18,h-.36),
          at(x+.16,.85),at(x+.22,.04),at(x+.07,.04),at(x,.75),
          at(x-.13,.04),at(x-.24,.04),at(x-.13,.85),at(x-.17,h-.4)],
         FRAME,.23,FRAME)
    line([at(x-.15,h-.42),at(x-.26,h-.92)],FRAME,1.02)
    line([at(x+.15,h-.42),at(x+.34,h-.85)],FRAME,1.02)


def cross_section():
    title(23,71,'01','Radial frame   /   A–A','1:100   /   LOOKING NORTH THROUGH THE ATRIUM    [02, 03]')
    scale_bar(423,71,100,2,4)
    ox,oy=272,269
    def at(x,h):
        return ox+10*x,oy-10*h
    # Slab on grade and wall section. Omit subsurface work.
    slab=[at(-22,0),at(22,0),at(22,-.49),at(-22,-.49)]
    line(slab,PALE,.46,BLUE)
    hatch(slab,2.1,FRAME,.26)
    line([at(-23,0),at(23,0)],PALE,.75)
    for x in [-PIN,0,PIN]:
        line([at(x,-.8),at(x,15 if x==0 else 12.4)],BLUE,.26,dash=[4,1,.6,1])
    for side in [-1,1]:
        a=side*WALL
        near=a-side*.32
        wall=[at(a,0),at(a,EAVE),at(near,EAVE),at(near,0)]
        line(wall,PALE,.56,HALO)
        hatch(wall,1.7,FRAME,.19)
        box(*at(min(a,a+side*.58),EAVE+.39),5.8,3.9,PALE,.41,BLUE)
        box(*at(min(a,a+side*.12),.56),1.2,5.6,PALE,.33,FRAME)
        roof=[(side*WALL,EAVE),(side*3.2,14.128),(side*3.2,PEAK-.23),(0,PEAK)]
        edge=[at(*v) for v in roof]
        line(edge,PALE,1.33)
        line([(x,y-1.27) for x,y in edge],FRAME,.26)
        for i in range(10):
            y=14.17+i*.246
            line([at(side*3.05,y),at(side*3.35,y)],TEAL,.36)
        for x in [.16,.8,1.6,2.4,3.08]:
            line([at(side*x,14.5),at(side*x,PEAK-.23)],BLUE,.25)
        for s in [.35,.16]:
            box(*at(side*PIN-s,s*1.5),20*s,15*s,PALE,.41,BLUE)
        for x in [7.,14.]:
            h=14.63-(14.63-EAVE)*x/WALL
            box(*at(side*x-.14,h-.15),2.8,2.5,PALE,.33,BLUE)
            if x==14.:
                line([at(side*x,h-.4),at(side*x,h-1.96)],FRAME,.41)
                line([at(side*x-.12,h-1.98),at(side*x+.12,h-1.98),
                      at(side*x+.33,h-2.23),at(side*x-.33,h-2.23)],FRAME,.24,BLUE)
                line([at(side*x-.32,h-2.24),at(side*x+.32,h-2.24)],GOLD,.63)
    draw_frame(at,1.)
    for x,h in [(-12.65,1.8),(-11.96,1.65),(5.1,1.7),(14.4,1.8),(15.42,1.62)]:
        figure(at,x,h)
    for side,s in [(-1,'WEST   /   LOADING'),(1,'EAST   /   PARK')]:
        text(*at(side*17.2,-1.25),s,3.72,FRAME,MONO,'center')
    dim(at(-PIN,0),at(PIN,0),"""134' 6"    /    41.00 m   [02]""",22,GOLD,4.35)
    dim(at(-WALL,0),at(-WALL,PEAK),"55'    /    16.76 m   [03]",-22,AQUA,4.1)
    dim(at(WALL,0),at(WALL,EAVE),"37'    /    11.28 m   [03]",21,AQUA,4.1)
    dim(at(0,0),at(0,RIDGE),"""47' 3"    /    14.40 m   [02]""",0,GOLD,4.35)
    line([at(0,PEAK),at(-WALL,PEAK)],AQUA,.23,dash=[2,1.4])
    line([at(2,PEAK-.2),(319,91),(381,91)],FRAME,.32)
    text(381,85,'Raised roof monitor',4.55,PALE,BOLD,'right')
    line([at(-12,10.65),(132,193),(100,193)],FRAME,.32)
    text(100,200,'Riveted steel truss',4.45,PALE,BOLD)
    line([at(PIN-2.24,8.4),(432,200),(397,200)],FRAME,.32)
    text(397,207,'Deep knee',4.6,PALE,BOLD)
    line([at(0,RIDGE),(294,163),(331,163)],TEAL,.33)
    text(331,170,'Crown pin',4.6,TEAL,BOLD,'right')
    line([at(-PIN,.5),(92,237),(113,237)],TEAL,.33)
    text(94,230,'Base pin',4.5,TEAL,BOLD)
    text(272,304,'The steel frame spans between its two base pins. The exterior walls stand farther apart at ~42.67 m.',4.6,FRAME,SANS,'center')


def entrance():
    title(546,71,'02','The east doors','1:100   /   FROM THE ROTUNDA   ·   INTERPRETED ELEVATION   [01–03]')
    xmid,y0=685,229
    x0,x1=551,813
    box(x0,y0-112.78,x1-x0,112.78,BLUE,.3,'#0e3452')
    for i in range(1,22):
        y=y0-i*5.05
        line([(x0,y),(x1,y)],'#194363',.17)
    for y,h in [(y0-116.55,2.15),(y0-114.4,1.65),(y0-111.55,.9),(y0-109.7,1.46),(y0-5.6,1.05)]:
        box(x0,y,x1-x0,h,FRAME,.3,BLUE)
    for x in [554,806]:
        line([(x,y0-121),(x,y0+3)],FRAME,.32,dash=[3,1.5])
    for i,(dx,w,h) in enumerate([(-86.14,64.008,64.5),(0,44.5,75.6),(86.14,36.5,63.5)]):
        x=xmid+dx
        a,b=x-w/2,x+w/2
        y=y0-h
        for side,edge in [(-1,a),(1,b)]:
            u=edge+side*2.6
            box(u-2.6,y,5.2,h,FRAME,.42,HALO)
            for dy,hh,ww in [(y,4.2,7.6),(y0-5,5.,7.),(y0-6,1,6.)]:
                box(u-ww/2,dy,ww,hh,PALE,.32,BLUE)
            line([(u,y+5.2),(u,y0-6)],FRAME,.25)
        for dh,ww,hh in [(-3.6,7.7,3.6),(-4.9,9.1,1.3),(-.3,6.7,.3)]:
            box(a-ww,y+dh,w+ww*2,hh,PALE,.32,BLUE)
        box(a,y,w,h,PALE,.54,INK)
        cols=[8,6,4][i]
        rows=[4,10,8][i]
        bottom=y0-(32.766+2.5 if i==0 else 3.7)
        cw,rh=w/cols,(bottom-y)/rows
        for col in range(cols):
            for row in range(rows):
                lx,ly=a+col*cw,y+row*rh
                box(lx,ly,cw,rh,TEAL,.35)
                box(lx+.65,ly+.65,cw-1.3,rh-1.3,AQUA,.19)
                line([(lx+.65,ly+.65),(lx+cw-.65,ly+rh-.65)],TEAL,.43)
                line([(lx+cw-.65,ly+.65),(lx+.65,ly+rh-.65)],TEAL,.43)
        box(a,bottom,w,2.5 if i==0 else 3.7,TEAL,.37,BLUE)
        if i:
            line([(x,y),(x,y0)],TEAL,.82)
            for s in [-1,1]:
                line([(x+s*1.32,y0-9),(x+s*1.32,y0-12)],GOLD,.5)
    line([(x0-3,y0),(x1+3,y0)],PALE,.74)
    dim((598.86-32.004,y0),(598.86+32.004,y0),"21'   /   6.40 m",12,GOLD,3.86)
    dim((630.864,y0),(630.864,y0-32.766),"""10' 9" """,9.85,GOLD,3.8)
    marker((598.86,212),'1',GOLD,4.65)
    figure(lambda u,v:(xmid+10*u,y0-10*v),4.5,1.8)
    figure(lambda u,v:(xmid+10*u,y0-10*v),5.52,1.7)
    line([(668,164),(638,137),(596,137)],TEAL,.34)
    text(596,131,'Painted lattice',4.65,TEAL,BOLD)
    text(551,258,'01    /    MAIN PUBLIC OPENING',4.6,GOLD,MONO)
    for j,s in enumerate(['The venue plan puts the public entrance south of the central doors.',
                          'The 2013 photographs show a repeating wood lattice on the park side.',
                          'The drawing adapts this pattern above the main opening.',
                          'See sheet A–01 for published door sizes.']):
        text(551,271+8.35*j,s,4.6,PALE)


def gallery():
    title(23,334,'03','Mezzanine & bridge','1:300   /   FLOOR AT ~4.72 m   ·   PARTIAL PLAN    [01, 02]')
    p=Plan((265,884),1000/300,26.5)
    north(484,346,-p.rot-YAW)
    c.saveState()
    box(27,352,494,190,clip=True)
    wall_grid(p,-2,-51)
    circle_rooms(p,True)
    p.area(-13.89,-14.6,134.55,137.95,GOLD,GOLD,.45)
    # The public decks follow the inside radius. The rear rooms sit beyond the bridge.
    pts=[(-14.6,125.2,147.5),(-22.4,125.2,147.5),(-24.4,130.6,145.8),
         (-34.5,130.6,145.8),(-36.5,134.4,145.8),(-44.6,134.4,145.8)]
    def edge(i,offset):
        path=[]
        for a,b in zip(pts,pts[1:]):
            n=math.ceil(abs(a[0]-b[0])/2)
            path.extend(p.at(a[0]+(b[0]-a[0])*j/n,a[i]+(b[i]-a[i])*j/n+offset) for j in range(n))
        path.append(p.at(pts[-1][0],pts[-1][i]+offset))
        return path
    line(edge(1,0)+edge(2,0)[::-1],PALE,.72,HALO)
    for i,d in [(1,.37),(2,-.37)]:
        line(edge(i,d),FRAME,.27)
        for xy_ in edge(i,d):
            circle(xy_,.72,PALE,.22,TEAL)
    for t,u,a,b in [(-22.4,-24.4,125.2,147.5),(-34.5,-36.5,130.6,145.8)]:
        line([p.at(t,a),p.at(u,b)],FRAME,.27,dash=[1.5,1])
    for t,s in [(-26,'M8'),(-29,'M7'),(-32,'M6'),(-35,'M5')]:
        p.area(t+1.5,t-1.5,145.8,153.2,HALO,PALE,.51)
        p.label(t,150.25,s,4.5)
        p.entry(t,145.8,1.55)
    for t,r,s,desc in [(-18.5,140.35,'M2','OVER BR 3 + 4'),(-29,139.8,'M3','CURVED GALLERY'),(-40,141.9,'M4','NORTH DECK')]:
        p.label(t,r,s,6.5)
        p.label(t,r-2.42,desc,3.55,TEAL,MONO)
    steps(p,-48.1,-44.6,136.3,139.3,28)
    arrow(p.arc(-44.6,-36.4,136.3)+p.arc(-35.6,-23.5,134.2)+p.arc(-22.6,-14.8,135.8),GOLD,.54,True)
    p.label(-28.8,122.3,'OPEN TO BROADWAY BELOW',4.75,FRAME,MONO)
    p.label(-7.5,120.8,'OPEN TO ATRIUM',4.35,FRAME,MONO)
    p.label(-43.6,129.9,'OVER BR 5',4,FRAME,MONO)
    p.label(-48.2,142.4,'STAIR',3.75,TEAL,MONO)
    line([p.at(-14.24,136.26),p.at(-13.8,125.2),p.at(-12.3,125.2)],GOLD,.36)
    p.label(-12.55,123.7,'LINK',4.15,GOLD,MONO)
    dim(p.at(-10.22,127.36),p.at(-10.22,145.16),'~17.8 m',-36,AQUA)
    c.restoreState()
    scale_bar(218,534,300,5,5)


def perspective():
    title(546,334,'04','How the roof turns','RADIAL FRAMING   /   AXONOMETRIC    [02]')
    angles=[i*11.5824/RM for i in range(-2,3)]
    def at(x,h,t):
        r=RM+x
        a=r*math.cos(t)-RM
        b=r*math.sin(t)
        return 681+3.12*(a-b),447+1.26*(a+b)-3.62*h
    footprint=[at(x,0,t) for x in [-WALL,WALL] for t in (angles if x<0 else angles[::-1])]
    line(footprint,FRAME,.34,INK)
    for t in angles:
        line([at(-WALL,0,t),at(WALL,0,t)],BLUE,.22)
    for x in (-WALL,-PIN,PIN,WALL):
        line([at(x,0,t) for t in angles],FRAME,.23)
    for t in angles:
        draw_frame(lambda x,h:at(x,h,t),.27)
        for x in [-PIN,PIN]:
            line([at(x,0,t),at(x,.5,t)],PALE,.41)
    for x in [0,-7,7,-14,14]:
        h=RIDGE-(RIDGE-EAVE+.11)*abs(x)/PIN
        line([at(x,h,t) for t in angles],TEAL,.47)
    for a,b in zip(angles,angles[1:]):
        if a>=0:
            break
        for sign in [-1,1]:
            profile=[(sign*WALL,EAVE),(sign*3.2,14.13),(sign*3.2,PEAK-.23),(0,PEAK)]
            for (x,h),(y,g) in zip(profile,profile[1:]):
                pts=[at(x,h,a),at(x,h,b),at(y,g,b),at(y,g,a)]
                line(pts,PALE,.39,BLUE)
                for i in range(1,7):
                    t=a+(b-a)*i/7
                    line([at(x,h,t),at(y,g,t)],FRAME,.18)
    text(552,365,'38 ft   /   11.58 m   [02]',4.5,GOLD,MONO)
    text(552,373,'Typical spacing at mid-radius',4.15,FRAME)
    text(550,519,'The trusses radiate from a common centre. Each bay widens toward the west wall.',4.25,PALE)
    text(550,528,'The section uses the 2013 frame dimensions [02]. The operator lists a 48 ft central',4.25,FRAME)
    text(550,537,'ceiling [03]. Roof surfaces, knee profiles and deck heights follow the 3D model.',4.25,FRAME)


def section():
    page(2,'Structure & mezzanine','SECTION    /    DETAILS')
    line([(533,54),(533,554)],FRAME,.36)
    line([(10,316),(831,316)],FRAME,.42)
    cross_section()
    entrance()
    gallery()
    perspective()



def main():
    global c
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'native/bench-out/palace-garden')
    parser.add_argument('--width',type=int,default=6400,help='PNG width in pixels')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'Exhibition-Center.pdf'
    # Fix the issue date to keep reruns byte-for-byte reproducible.
    issue = datetime(2026,12,11,12,tzinfo=timezone.utc)
    os.environ.setdefault("SOURCE_DATE_EPOCH",str(int(issue.timestamp())))
    c=Canvas(str(path),pagesize=(W*mm,H*mm),pageCompression=1,invariant=1)
    c.setCreator('Earth Online  /  palace_blueprint.py')
    c.setTitle('Palace of Fine Arts  /  Exhibition Center')
    c.setAuthor('Earth Online')
    c.setSubject('Architectural interpretation  /  San Francisco')
    sheets=[('A01-Ground-floor',ground),('A02-Section',section)]
    for name,draw in sheets:
        c.bookmarkPage(name)
        c.addOutlineEntry(name.replace('-',' '),name)
        draw()
        c.showPage()
    c.save()
    print(path)
    with pdfium.PdfDocument(path) as doc:
        assert len(sheets)==len(doc)
        for i,(name,_) in enumerate(sheets):
            pg=doc[i]
            out=args.out/f'{name}.png'
            pg.render(scale=args.width/pg.get_width()).to_pil().save(out)
            print(out)


if __name__=='__main__':
    main()
