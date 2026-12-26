import Foundation
import MLX

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
let golden: [String: MLXArray] = try loadArrays(url: folder.appendingPathComponent("golden.safetensors"))
var failed = false

func check(_ name: String, _ y: MLXArray, _ reference: MLXArray, limit: Float) {
    let d = abs(y - reference).max().item(Float.self)
    let ok = d < limit      // false for NaN too
    failed = failed || !ok
    print("\(ok ? "PASS" : "FAIL")  \(name): max difference \(d) (limit \(limit))")
}

func nhwc(_ name: String) -> MLXArray { golden[name]!.transposed(axes: [0, 2, 3, 1]) }

for (file, limit) in [("unigen.safetensors", Float(1e-3)), ("unigen_app.safetensors", Float(5e-2))] {
    print(file)
    let g = try UniGen.Generator(weights: folder.appendingPathComponent(file), config: folder.appendingPathComponent("config.json"))
    let c = golden["c"]!.reshaped([-1, 128])
    check("CondEncoder", g.condition(style: golden["style"]!, a: golden["a"]!, b: golden["b"]!, mix: golden["mix"]!,
                                     t: golden["t"]!, r: golden["r"]!), c, limit: 1e-3)
    check("UNetCore", g.core(nhwc("x"), c), nhwc("v"), limit: limit)
    let start = Date()
    let image = g.sample(style: golden["s_style"]!, a: golden["s_a"]!, guidance: golden["s_w"]!, noise: nhwc("s_noise"))
    let seconds = Date().timeIntervalSince(start) / Double(image.dim(0))
    let d = abs(image - nhwc("s_img"))
    print("      full sample: max difference \(d.max().item(Float.self)), mean \(d.mean().item(Float.self)), \(seconds) s per image")
    if file == "unigen.safetensors" { check("full sample", image, nhwc("s_img"), limit: 1e-2) }
}
exit(failed ? 1 : 0)
