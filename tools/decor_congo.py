"""Dessine le fond des pages de connexion et d'inscription (fleuve Congo au crépuscule).

Usage : python tools/decor_congo.py      (demande playwright, Chrome et Pillow)
Résultat : frontend/assets/congo/scene-large.webp et scene-haute.webp
"""
import io
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "frontend" / "assets" / "congo"
INK, RAPHIA = "#0d1216", "#b99a6b"


def place(x, y, s, body, extra=""):
    return f'<g transform="translate({x} {y}) scale({s})" {extra}>{body}</g>'


def okapi():
    R = random.Random(4)
    hind = "M94 222C86 254 104 278 113 298C119 312 112 326 113 344L116 412L111 428H131L128 412L129 346C131 326 139 312 147 296C159 274 172 258 168 232Z"
    front = "M260 222C261 262 271 290 273 318C274 330 271 336 272 346L275 412L270 428H290L287 412L289 346C291 330 290 322 292 308C297 278 308 254 307 210Z"
    body = ("M95 238C90 206 110 187 146 183C184 178 214 178 238 164C264 148 284 122 301 90L332 114C324 140 314 166 309 194"
            "C306 224 292 245 268 251C230 263 180 266 146 257C116 257 99 255 95 238Z")

    def leg(name, d, x0, x1, top, light, skin):
        s, y = "", top
        while y < 318:
            w, end = R.uniform(3.2, 5.6), x1 - R.uniform(0, 26) * (1 if y < 290 else .2)
            s += f'<path d="M{x0} {y:.1f}Q{(x0 + end) / 2:.0f} {y + 9:.1f} {end:.0f} {y - 5:.1f}Q{(x0 + end) / 2:.0f} {y + 9 + w * 1.5:.1f} {x0} {y + w:.1f}Z"/>'
            y += w + R.uniform(5, 7.5)
        return (f'<clipPath id="{name}"><path d="{d}"/></clipPath><path d="{d}" fill="{skin}"/><g clip-path="url(#{name})" fill="{light}">{s}'
                f'<path d="M{x0} 330H{x1}V392H{x0}Z"/><path d="M{x0} 404H{x1}V413H{x0}Z"/><path d="M{x0} 336h{x1 - x0}v5h-{x1 - x0}z" fill="{skin}"/>'
                f'<path d="M{x0} 200H{x1}V430H{x0}Z" fill="url(#ombre)"/></g>')
    far = place(36, -7, 1, leg("p1", hind, 80, 180, 262, "#6f6658", "#120c0c")) + place(-30, -7, 1, leg("p2", front, 250, 315, 276, "#6f6658", "#120c0c"))
    return (far + '<path d="M97 214C84 228 84 254 80 274" fill="none" stroke="#1c1110" stroke-width="5" stroke-linecap="round"/><path d="M80 268q-9 18-4 32q9-12 8-31z" fill="#0c0808"/>'
            f'<path d="{body}" fill="url(#robe)"/>'
            '<path d="M96 222C98 200 116 188 146 183C184 178 214 178 238 164C264 148 284 122 301 90L305 93C289 126 268 153 241 169C216 183 184 183 148 188C120 192 104 204 96 222Z" fill="#c07a4c" opacity=".75" filter="url(#f1)"/>'
            + leg("p3", hind, 80, 180, 226, "#c9b898", "#24130f") + leg("p4", front, 250, 315, 262, "#c9b898", "#24130f")
            + '<path d="M307 80C291 72 270 54 267 36C287 38 309 54 318 73Z" fill="#2a1611"/><path d="M305 73C292 65 278 52 274 42C288 46 303 58 311 71Z" fill="#7d5443"/>'
            '<path d="M321 73C319 54 327 37 341 28C350 44 345 62 334 76Z" fill="#1d100d"/>'
            '<path d="M297 97C297 79 310 68 326 70C343 73 363 95 382 111C392 120 392 133 382 136C369 138 352 131 338 127C321 123 303 115 297 97Z" fill="#a8957a"/>'
            '<path d="M297 97C297 79 310 68 326 70C343 73 363 95 382 111C364 106 346 100 333 90C320 84 306 86 297 97Z" fill="#2a1611"/>'
            '<path d="M366 106C378 108 392 118 390 129C388 137 380 138 371 136C363 128 361 115 366 106Z" fill="#14100f"/>'
            '<path d="M300 106C312 122 338 128 370 136C350 136 318 130 300 106Z" fill="#14100f" opacity=".45"/>'
            '<path d="M317 72L318 57Q322 51 325 57L328 73Z" fill="#3a2018"/><path d="M328 91Q334 85 341 92Q335 96 328 91Z" fill="#090606"/><path d="M380 121q4 0 5 4q-4 0-5-4z" fill="#4a3d36"/>')


def ngoma():
    p = '<path d="M24 40C26 140 46 196 50 300Q90 312 130 300C134 196 154 140 156 40Z" fill="url(#bois)"/>'
    for y, w in ((150, 57), (186, 51), (248, 44)):
        p += f'<path d="M{90 - w} {y}Q90 {y + 14} {90 + w} {y}" fill="none" stroke="#0d0806" stroke-width="2.5"/><path d="M{90 - w} {y + 3}Q90 {y + 17} {90 + w} {y + 3}" fill="none" stroke="#9a6a42" stroke-width="1" opacity=".6"/>'
    for i in range(9):
        t = (i - 4) / 4.4
        x, y, w = 90 + 53 * math.sin(t * 1.35), 168 + 8 * math.cos(t * 1.5), 6.5 * math.cos(t * 1.2)
        p += f'<path d="M{x:.1f} {y - 13:.1f}l{w:.1f} 13l-{w:.1f} 13l-{w:.1f} -13z" fill="none" stroke="#b58a5c" stroke-width="1.6" opacity=".7"/>'
    for i in range(12):
        t = (i - 5.5) / 5.8
        x, x2 = 90 + 66 * math.sin(t * 1.5), 90 + 61 * math.sin(t * 1.5)
        y = 46 + 11 * math.cos(t * 1.5)
        p += f'<path d="M{x:.1f} {y:.1f}L{x2:.1f} {y + 46:.1f}" stroke="#a58c68" stroke-width="1.8"/><path d="M{x2 - 2:.1f} {y + 38:.1f}h4.5v17h-4.5z" fill="#0f0907"/>'
    return p + '<path d="M22 38Q90 74 158 38V45Q90 81 22 45Z" fill="#6d573c"/><ellipse cx="90" cy="39" rx="68" ry="15" fill="#a98f69"/><ellipse cx="90" cy="38" rx="60" ry="11.5" fill="url(#peau)"/>'


def rameur(x, lean):
    return (f'<g transform="translate({x} 0)"><path d="M-5 52L{lean - 7} 6Q{lean - 7} -4 {lean} -5Q{lean + 8} -4 {lean + 7} 8L8 52Z"/><ellipse cx="{lean + 2}" cy="-13" rx="5.6" ry="7"/>'
            f'<path d="M{lean - 5} 0L{lean + 12} 15L{lean + 22} 4M{lean + 5} 0L{lean + 18} 24" fill="none" stroke="{INK}" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<path d="M{lean + 25} -14L{lean + 12} 64" stroke="{INK}" stroke-width="2.4"/><path d="M{lean + 14} 50q-8 14-5 28q8-10 9-27z"/></g>')


def pirogue():
    coque = "M-14 42C50 56 250 57 322 36C304 62 284 68 250 68H50C20 68 0 58 -14 42Z"
    corps = f'<g fill="{INK}">{rameur(52, 4)}{rameur(218, 5)}<path d="M108 52q6-13 22-12q12-9 26 0q18-1 22 12z"/><path d="{coque}"/></g><path d="M-14 42C50 56 250 57 322 36" fill="none" stroke="#d09a68" stroke-width="1.6" opacity=".7"/>'
    return f'<g transform="translate(0 134) scale(1 -1)" opacity=".3" filter="url(#f3)">{corps}</g>' + corps


def wagenia():
    R = random.Random(2)
    p = ''
    for x in range(0, 300, 58):
        a, b = R.uniform(-6, 6), R.uniform(-8, 8)
        p += f'<path d="M{x - 24} 150L{x + 12 + a:.0f} {-8 + b:.0f}M{x + 26} 150L{x - 10 + a:.0f} {-4 + b:.0f}M{x + 8} 150L{x + a:.0f} {2 + b:.0f}"/>'
    p += '<path d="M-34 34L276 28M-30 72L286 68M-26 106L280 108M-20 36L34 70M96 32L150 70M208 30L262 68"/>'
    k = ''
    for x in (30, 88, 146, 204):
        k += f'<path d="M{x - 15} 78L{x - 2} 146h4L{x + 15} 78Q{x} 85 {x - 15} 78Z" fill="{INK}" opacity=".85"/><ellipse cx="{x}" cy="78" rx="15" ry="4.5" fill="none" stroke="#8d6c4c" stroke-width="1.4"/><path d="M{x - 7} 81L{x - 1} 144M{x + 7} 81L{x + 1} 144M{x - 11} 100Q{x} 105 {x + 11} 100M{x - 7} 118Q{x} 122 {x + 7} 118" fill="none" stroke="#8d6c4c" stroke-width="1" opacity=".8"/>'
    return f'<g fill="none" stroke="{INK}" stroke-width="3.4" stroke-linecap="round">{p}</g>{k}'


def palmier(h, seed, c):
    R, p = random.Random(seed), f'<path d="M-7 0Q3 {-h / 2} -3 {-h}L5 {-h}Q13 {-h / 2} 9 0Z" fill="{c}"/>'
    for i in range(17):
        a = math.radians(-195 + i * 13.2 + R.uniform(-5, 5))
        n, dx, dy = R.uniform(88, 122), math.cos(a), math.sin(a)
        q = [(0 + dx * n * t, -h + dy * n * t + 44 * t * t * (.6 + abs(dx))) for t in [j / 22 for j in range(23)]]
        p += f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in q)}" fill="none" stroke="{c}" stroke-width="2.4"/><g stroke="{c}" stroke-width="1.7">'
        for j in range(3, 23):
            (x, y), (u, v) = q[j], q[j - 1]
            t, m = math.atan2(y - v, x - u), 25 * math.sin(math.pi * (j / 26) ** .7) + 4
            for s in (-1, 1):
                b = t + s * .85
                p += f'<path d="M{x:.1f} {y:.1f}l{math.cos(b) * m:.1f} {math.sin(b) * m + 5:.1f}"/>'
        p += '</g>'
    return p


def foret(w, y, c, amp, grain, seed, geants=0):
    R, p = random.Random(seed), ''
    f = [(R.uniform(.004, .03), R.uniform(0, 6), R.uniform(.3, 1)) for _ in range(6)]

    def crete(x): return y - amp * (.5 + sum(a * math.sin(x * k + d) for k, d, a in f) / 5)
    x = -20
    while x < w + 20:
        t = crete(x)
        for _ in range(3):
            p += f'<ellipse cx="{x + R.uniform(-grain, grain):.0f}" cy="{t + R.uniform(-.5, 1.2) * grain:.0f}" rx="{R.uniform(.4, 1.1) * grain:.1f}" ry="{R.uniform(.3, .8) * grain:.1f}"/>'
        p += f'<path d="M{x:.0f} {t:.0f}h{grain + 1:.0f}V{y + 60}h-{grain + 1:.0f}z"/>'
        x += grain * .7
    for _ in range(geants):
        x, h = R.uniform(0, w), R.uniform(1.1, 1.7) * amp
        t = crete(x) - h
        p += f'<path d="M{x - 2:.0f} {y}L{x - 1.2:.0f} {t:.0f}h2.6L{x + 3:.0f} {y}Z"/>'
        for _ in range(60):
            u = R.gauss(0, .42)
            p += f'<ellipse cx="{x + u * h * .75:.0f}" cy="{t + abs(u) * h * .22 + R.uniform(-.1, .1) * h:.0f}" rx="{R.uniform(4, 11):.1f}" ry="{R.uniform(2.5, 6):.1f}"/>'
    return f'<g fill="{c}">{p}</g>'


def berge(points, x0, x1, seed, w):
    """Rive sombre, bordée d'herbes hautes."""
    R = random.Random(seed)
    haut = lambda x: points(x) + 4 * math.sin(x / 23) + 3 * math.sin(x / 9)
    p = f'<path d="M{x0} 3000' + "".join(f"L{x} {haut(x):.0f}" for x in range(x0, x1 + 1, 8)) + f'L{x1} 3000Z" fill="url(#rive)"/><g fill="none" stroke-linecap="round">'
    for _ in range(int((x1 - x0) * 1.5)):
        x, h, l = R.uniform(x0, x1), R.uniform(8, 40) * R.uniform(.5, 1), R.uniform(-14, 14)
        y = haut(x) + R.uniform(0, 50)
        p += f'<path d="M{x:.0f} {y + 4:.0f}q{l * .2:.1f} {-h * .7:.0f} {l:.1f} {-h:.0f}" stroke="{R.choice(["#0b1112", "#11191a", "#1b2420", "#2d2c22"])}" stroke-width="{R.uniform(1, 2.4):.1f}"/>'
    return p + '</g>'


def volcan():
    d = "M-260 330C-120 300 -20 190 70 78Q92 62 116 68Q142 62 166 74C250 180 360 296 520 330Z"
    return ('<ellipse cx="118" cy="46" rx="120" ry="60" fill="#d4573a" opacity=".45" filter="url(#f20)"/>'
            '<path d="M116 66C96 20 150 -10 134 -60C124 -110 210 -130 290 -150C240 -100 190 -90 186 -50C184 0 146 20 130 66Z" fill="#8e8188" opacity=".5" filter="url(#f12)"/>'
            f'<path d="{d}" fill="url(#roche)"/><path d="M76 74Q92 62 116 68Q142 62 162 73Q118 82 76 74Z" fill="#e0764a" opacity=".8" filter="url(#f1)"/>'
            '<g fill="none" stroke="#2b3443" opacity=".35" filter="url(#f1)" stroke-width="5"><path d="M96 84C80 150 30 220 -40 290M122 84C124 160 110 230 80 310M146 84C180 160 230 240 300 305M134 90C160 190 170 240 200 320"/></g>')


def kuba(w, y, h):
    """Bande inspirée des velours kuba du Kasaï : entrelacs en raphia, ton sur ton."""
    u = h / 2
    def los(k): return f'M{u} {u * (1 - k)}L{u * (1 + k)} {u}L{u} {u * (1 + k)}L{u * (1 - k)} {u}Z'
    m = "".join(f'<path d="{los(k)}" stroke-width="{e}"/>' for k, e in ((1, 5), (.78, 2), (.58, 5), (.36, 2)))
    coins = "".join(f'<path d="M{a} {u * .45:.1f}L{abs(a - u * .45):.1f} 0M{a} {h - u * .45:.1f}L{abs(a - u * .45):.1f} {h}" stroke-width="3"/>' for a in (0, h))
    return (f'<pattern id="k" width="{h}" height="{h}" patternUnits="userSpaceOnUse" y="{y}"><path d="M0 0H{h}V{h}H0Z" fill="#17130f"/><g fill="none" stroke="{RAPHIA}" opacity=".72">{m}{coins}</g><path d="{los(.17)}" fill="#8a3b28"/></pattern>'
            '<pattern id="t" width="3" height="3" patternUnits="userSpaceOnUse"><path d="M0 0H3M0 0V3" stroke="#000" stroke-width="1" opacity=".5"/></pattern>'
            f'<path d="M0 {y}H{w}v{h}H0Z" fill="url(#k)"/><path d="M0 {y}H{w}v{h}H0Z" fill="url(#t)"/><path d="M0 {y - 2}H{w}v2H0Z" fill="{RAPHIA}" opacity=".6"/>')


def eau(w, y, h, sx, seed):
    R, p = random.Random(seed), ''
    for _ in range(420):
        t = R.random() ** 1.6
        v = y + 4 + t * h
        x = sx + R.gauss(0, 46 + 150 * t) if R.random() < .6 else R.uniform(0, w)
        n = R.uniform(10, 46) * (.5 + t)
        p += f'<path d="M{x - n:.0f} {v:.0f}Q{x:.0f} {v - 1.6:.1f} {x + n:.0f} {v:.0f}Q{x:.0f} {v + 1.6:.1f} {x - n:.0f} {v:.0f}Z" opacity="{R.uniform(.12, .6) * math.exp(-((x - sx) / 420) ** 2) + .05:.2f}"/>'
    return f'<path d="M0 {y}H{w}V{y + h}H0Z" fill="url(#eau)"/>', f'<g fill="#f0c08e">{p}</g>'


def scene(w, h, hy, sx, loin, pres, bande):
    """hy : ligne d'eau, sx : position du soleil."""
    f = "".join(f'<filter id="f{n}" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="{n if n < 20 else 36}"/></filter>' for n in (1, 3, 12, 20))
    def deg(i, stops, v="0 0 0 1"):
        a, b, c, d = v.split()
        return f'<linearGradient id="{i}" x1="{a}" y1="{b}" x2="{c}" y2="{d}">' + "".join(f'<stop offset="{o}" stop-color="{c}" stop-opacity="{q}"/>' for o, c, q in stops) + '</linearGradient>'
    defs = (f + deg("ciel", [(0, "#17263a", 1), (.45, "#44566b", 1), (.75, "#a1826f", 1), (1, "#dba46f", 1)]) + deg("eau", [(0, "#b58764", 1), (.25, "#5d6468", 1), (1, "#14222f", 1)])
            + deg("robe", [(0, "#4a281d", 1), (.45, "#2c1712", 1), (1, "#150c0b", 1)]) + deg("ombre", [(0, "#000", 0), (1, "#0b0c0e", .5)])
            + deg("roche", [(0, "#3d4557", 1), (1, "#8a7672", 1)]) + deg("rive", [(0, "#1a211e", 1), (.02, "#0c1213", 1), (1, "#0a0f11", 1)])
            + deg("bois", [(0, "#7a4b2c", 1), (.3, "#4b2c1b", 1), (1, "#150d0a", 1)], "0 0 1 0") + deg("peau", [(0, "#d8c19a", 1), (1, "#8f7753", 1)], "0 0 1 0")
            + deg("brume", [(0, "#dcae84", 0), (.6, "#dcae84", .5), (1, "#dcae84", 0)]) + deg("voile", [(0, "#0b1420", .35), (.3, "#0b1420", 0), (.8, "#0b1420", 0), (1, "#0b1420", .4)])
            + '<filter id="grain" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".8" numOctaves="2" seed="3"/><feColorMatrix values="0 0 0 0 .5 0 0 0 0 .5 0 0 0 0 .5 .5 .5 0 0 -.36"/></filter>')
    arbres = foret(w, hy - 22, "#6f6f70", 70, 7, 3) + f'<path d="M0 {hy - 150}H{w}v160H0Z" fill="url(#brume)"/>' + foret(w, hy - 8, "#3d4a4c", 62, 8, 8, 5 if w > 1200 else 3)
    arbres += f'<path d="M0 {hy - 80}H{w}v90H0Z" fill="url(#brume)" opacity=".6"/>' + foret(w, hy, "#1c282a", 34, 8, 11, 3)
    fond, reflets = eau(w, hy, h - hy, sx, 6)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><defs>{defs}<clipPath id="o"><path d="M0 {hy}H{w}V{h}H0Z"/></clipPath><clipPath id="s"><path d="M0 0H{w}V{hy}H0Z"/></clipPath></defs>'
            f'<path d="M0 0H{w}V{hy}H0Z" fill="url(#ciel)"/><circle cx="{sx}" cy="{hy - 190}" r="170" fill="#f3bd86" opacity=".55" filter="url(#f20)"/><circle cx="{sx}" cy="{hy - 190}" r="40" fill="#fbe0b8"/>'
            f'<g clip-path="url(#s)">{loin}{arbres}</g>{fond}<g clip-path="url(#o)"><g transform="translate(0 {2 * hy}) scale(1 -1)" opacity=".5" filter="url(#f3)">{arbres}</g>{reflets}</g>'
            f'{pres}<path d="M0 0H{w}V{h}H0Z" fill="url(#voile)"/>{bande}<rect width="{w}" height="{h}" filter="url(#grain)" opacity=".16"/></svg>')


LARGE = (1920, 1200, scene(1920, 1200, 800, 600, place(1330, 455, 1, volcan()),
    place(1400, 728, .8, wagenia()) + place(1235, 868, .8, pirogue()) + place(85, 1050, 1.5, palmier(397, 5, "#131c1e")) + place(1800, 1060, 1.75, palmier(390, 9, "#0f1719"))
    + berge(lambda x: 1010 + 50 * (x / 760) ** 3 * 2.2, 0, 800, 1, 1920) + place(60, 535, 1.14, okapi()) + berge(lambda x: 1034 + 60 * (x / 760) ** 3 * 2.2, 0, 800, 7, 1920)
    + berge(lambda x: 1010 + 110 * ((1920 - x) / 560) ** 3, 1360, 1920, 2, 1920) + place(1600, 760, .92, ngoma()) + berge(lambda x: 1040 + 110 * ((1920 - x) / 560) ** 3, 1360, 1920, 3, 1920),
    kuba(1920, 1144, 56)))
HAUTE = (1000, 2200, scene(1000, 2200, 1770, 290, place(560, 1425, .95, volcan()),
    place(690, 1706, .72, wagenia()) + place(560, 1830, .78, pirogue()) + place(80, 2010, 1.3, palmier(451, 5, "#131c1e")) + place(940, 2010, 1.25, palmier(438, 9, "#0f1719"))
    + berge(lambda x: 1990 + 30 * math.sin(x / 300), 0, 1000, 1, 1000) + place(90, 1588, 1, okapi()) + place(740, 1800, .74, ngoma()) + berge(lambda x: 2022 + 20 * math.sin(x / 300), 0, 1000, 7, 1000),
    kuba(1000, 2146, 54)))


def main():
    from PIL import Image
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        for nom, (w, h, svg) in (("scene-large", LARGE), ("scene-haute", HAUTE)):
            page = b.new_page(viewport={"width": w, "height": h})
            page.set_content(f'<style>*{{margin:0}}svg{{display:block}}</style>{svg}')
            im = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            im.save(OUT / f"{nom}.webp", quality=80, method=6)
            print(nom, im.size, (OUT / f"{nom}.webp").stat().st_size // 1024, "Ko")
        b.close()


if __name__ == "__main__":
    main()
