// The simulation viewport is 2240 × 1120. Translate it without distorting the field.
#let ink = rgb("142331")
#let cream = rgb("fff9ee")
#let book = ("Baskerville Old Face", "Libertinus Serif")
#let italic = ("Georgia", "Libertinus Serif")
#let sans = ("Franklin Gothic Book", "Segoe UI", "Libertinus Serif")
#let bold = ("Franklin Gothic", "Segoe UI", "Libertinus Serif")
#let at(x, y, size, body, face: sans, slant: false, space: 0em, color: ink) = place(
  top + left, dx: x, dy: y,
  text(font: face, size: size, fill: color, tracking: space, style: if slant { "italic" } else { "normal" },
    weight: "regular", top-edge: "cap-height", bottom-edge: "baseline", hyphenate: false, body),
)
#let sleeve(kind) = {
  let wide = kind == "wide"
  let print = kind == "print"
  let w = if wide { 1200pt } else if print { 210mm } else { 864pt }
  let h = if wide { 628pt } else if print { 297mm } else { 1080pt }
  let unit = if wide { 1pt } else { h / 1080 }
  let scale = if wide { 1200/1400 } else { 1 }
  let offset = if wide { 320 } else if print { 452 } else { 400 }
  let crop-y = if wide { 195 } else { 0 }
  set page(width: w, height: h, margin: 0pt, header: none, footer: none)
  set par(first-line-indent: 0pt, justify: false)
  place(top + left, dx: -offset * unit * scale, dy: -crop-y * unit * scale,
    image("figures/centreline.png", width: 2240 * unit * scale, height: 1120 * unit * scale,
      alt: "Air speed on a vertical cut through the DrivAer car, with equal-speed contours and a low-speed wake."))
  if wide {
    at(68pt, 48pt, 23pt, [APAC HPC-AI 2026], face: bold, space: 0.05em)
    at(902pt, 48pt, 23pt, [VNUHCM-Saigon Scalers])
    at(62pt, 118pt, 119pt, [Beyond the], face: book, space: -0.035em)
    at(64pt, 220pt, 105pt, [fastest run], face: italic, slant: true, space: -0.045em)
    at(68pt, 562pt, 29pt, [Tuning Qwen and OpenFOAM], color: cream)
  } else {
    let m = 60 * unit
    at(m, 65 * unit, 23 * unit, [APAC HPC-AI 2026], face: bold, space: 0.055em)
    at(m - 4 * unit, 157 * unit, 135 * unit, [Beyond the], face: book, space: -0.035em)
    at(m - 5 * unit, 274 * unit, 118 * unit, [fastest run], face: italic, slant: true, space: -0.045em)
    at(m, 435 * unit, 37 * unit, [Tuning Qwen and OpenFOAM], space: -0.015em)
    at(m, 876 * unit, 32 * unit, [Ninh Hoang Tai Phat  &  Tran Hai Dong], color: cream)
    at(m, 939 * unit, 26 * unit, [VNUHCM-Saigon Scalers], color: rgb("acc9c3"))
    if print {
      at(m, 1020 * unit, 17 * unit, [DrivAer · Speed contours on the vertical centre plane, iteration 150], color: cream)
    }
  }
}
