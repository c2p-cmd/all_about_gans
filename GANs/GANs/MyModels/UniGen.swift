//
//  UniGen.swift
//  GANs
//
//  One flow-matching model for four styles (QuickDraw, CIFAR-10, MNIST, Fashion-MNIST).
//  Direct port of unified/mlx_port/unigen_mlx.py; checked against PyTorch by unified/swift_parity.
//

import Foundation
import MLX
import MLXNN

enum UniGen: DomainModel {
    /// Size of the starting noise. The model has no latent vector: it turns 32x32x3 noise into an image.
    static let latentDim = 32 * 32 * 3
    static var url: URL { Bundle.main.url(forResource: "unigen", withExtension: "safetensors")! }
    static var configURL: URL { Bundle.main.url(forResource: "unigen_config", withExtension: "json")! }
    
    static func loadPretrained() throws -> Generator {
        try Generator(weights: url, config: configURL)
    }
    
    struct Config: Decodable {
        let styles: [String]
        let classes: [String]
        let style_classes: [String: [String]]
        let no_class: Int
        let steps: Int
        let guidance: [String: Float]
        let grey_styles: [String]
        
        init(from url: URL) throws {
            self = try JSONDecoder().decode(Config.self, from: Data(contentsOf: url))
        }
        
        static let bundled = try? Config(from: configURL)
    }
    
    static func title(forStyle style: String) -> String {
        ["quickdraw": "Quick Draw", "cifar10": "CIFAR-10", "mnist": "MNIST", "fashion": "Fashion MNIST"][style] ?? style
    }
    
    final class Generator: Module {
        let config: Config
        private let weights: [String: MLXArray]
        private let coreType: DType
        
        init(weights url: URL, config configURL: URL) throws {
            config = try Config(from: configURL)
            var loaded: [String: MLXArray] = try loadArrays(url: url)
            for (name, value) in loaded where value.ndim == 4 {
                // PyTorch conv (out, in, H, W), transposed conv (in, out, H, W) -> MLX (out, H, W, in)
                let axes = name == "core.condmap.stem.weight" ? [1, 2, 3, 0] : [0, 2, 3, 1]
                loaded[name] = contiguous(value.transposed(axes: axes))
            }
            guard let out = loaded["core.out.weight"] else {
                throw CocoaError(.fileReadCorruptFile)
            }
            eval(Array(loaded.values))
            weights = loaded
            coreType = out.dtype
            super.init()
        }
        
        // MARK: - Network
        
        private func w(_ name: String) -> MLXArray { weights[name]! }
        
        /// PyTorch's hardsigmoid
        private func hardSigmoid(_ x: MLXArray) -> MLXArray { clip(x / 6 + 0.5, min: 0, max: 1) }
        
        private func conv(_ name: String, _ x: MLXArray, stride: Int = 1) -> MLXArray {
            let k = w("core.\(name).weight")
            return conv2d(x, k, stride: .init(stride), padding: .init(k.dim(1) / 2)) + w("core.\(name).bias")
        }
        
        private func block(_ name: String, _ x: MLXArray, _ c: MLXArray) -> MLXArray {
            let h = relu(conv("\(name).conv1", x)) * hardSigmoid(conv("\(name).gate", c))
            let skip = weights["core.\(name).skip.weight"] == nil ? x : conv("\(name).skip", x)
            return relu(conv("\(name).conv2", h) + skip)
        }
        
        /// x (N, 32, 32, 3), condition (N, 128) -> velocity (N, 32, 32, 3)
        func core(_ input: MLXArray, _ condition: MLXArray) -> MLXArray {
            let x = input.asType(coreType)
            let c = condition.asType(coreType).expandedDimensions(axes: [1, 2])
            
            var maps = [4: relu(convTransposed2d(c, w("core.condmap.stem.weight")) + w("core.condmap.stem.bias"))]
            for r in [8, 16, 32] { maps[r] = upsampleNearest(x: maps[r / 2]!) }
            
            var h = relu(conv("stem.conv", x))
            var skips = [Int: MLXArray]()
            for r in [32, 16, 8, 4] {
                h = block("enc\(r)_a", concatenated([h, maps[r]!], axis: -1), c)
                h = block("enc\(r)_b", h, c)
                if r != 4 {
                    skips[r] = h
                    h = relu(conv("down\(r).conv", h, stride: 2))
                }
            }
            for r in [8, 16, 32] {
                h = relu(conv("up\(r).conv", upsampleNearest(x: h)))
                h = block("dec\(r)_a", concatenated([h, skips[r]!, maps[r]!], axis: -1), c)
                h = block("dec\(r)_b", h, c)
            }
            return conv("out", h).asType(.float32)
        }
        
        private func linear(_ name: String, _ x: MLXArray) -> MLXArray {
            matmul(x, w("cond.\(name).weight").T) + w("cond.\(name).bias")
        }
        
        private func timeFeatures(_ t: MLXArray, count n: Int = 64) -> MLXArray {
            let f = exp(MLXArray(0..<n).asType(.float32) * Float(-log(1000.0) / Double(n - 1)))
            let a = (t * Float(1000)).expandedDimensions(axis: 1) * f.expandedDimensions(axis: 0)
            return concatenated([cos(a), sin(a)], axis: 1)
        }
        
        func condition(style: MLXArray, a: MLXArray, b: MLXArray, mix: MLXArray, t: MLXArray, r: MLXArray) -> MLXArray {
            let classes = w("cond.cls.weight")
            let ea = classes[a], eb = classes[b]
            var h = concatenated([
                w("cond.style.weight")[style],
                ea + mix.expandedDimensions(axis: 1) * (eb - ea),
                linear("time_t", timeFeatures(t)),
                linear("time_dt", timeFeatures(t - r)),
            ], axis: 1)
            for name in ["fc1", "fc2"] { h = silu(linear(name, h)) }
            return tanh(linear("fc3", h))
        }
        
        // MARK: - Sampler
        
        /// style, a, b: (N) label ids. guidance: (N); where all are 1 and there is no b, each step is a single pass.
        func sample(
            style: MLXArray, a: MLXArray, b: MLXArray? = nil,
            guidance: MLXArray, noise: MLXArray, steps: Int? = nil
        ) -> MLXArray {
            let n = style.dim(0), steps = steps ?? config.steps
            let guided = b != nil || any(guidance .!= 1).item(Bool.self)
            var labels = guided ? [full([n], values: MLXArray(Int32(config.no_class))), a] : [a]
            if let b { labels.append(b) }
            
            let k = labels.count
            let allLabels = concatenated(labels), allStyles = concatenated(Array(repeating: style, count: k))
            let g = guidance.reshaped([n, 1, 1, 1])
            let zero = zeros([n * k])
            var x = noise
            for i in 0..<steps {
                let t = zero + (1 - Float(i) / Float(steps))
                let c = condition(style: allStyles, a: allLabels, b: allLabels, mix: zero, t: t, r: t)
                let v = split(core(concatenated(Array(repeating: x, count: k)), c), parts: k)
                var velocity = v[0]
                for vi in v.dropFirst() { velocity = velocity + g * (vi - v[0]) }
                x = x - velocity / Float(steps)
                eval(x)
            }
            return clip(x, min: -1, max: 1)
        }
        
        /// Images (count, 32, 32, 3) in [-1, 1]. With `mixedWith`, both classes pull on the image at once.
        func generate(style: String, class name: String, mixedWith second: String? = nil, count: Int) -> MLXArray? {
            guard let s = config.styles.firstIndex(of: style), let a = config.classes.firstIndex(of: name) else { return nil }
            func ids(_ i: Int) -> MLXArray { full([count], values: MLXArray(Int32(i))) }
            let x = sample(
                style: ids(s), a: ids(a),
                b: second.flatMap { config.classes.firstIndex(of: $0) }.map(ids),
                guidance: full([count], values: MLXArray(config.guidance[style] ?? 1)),
                noise: MLXRandom.normal([count, 32, 32, 3])
            )
            guard config.grey_styles.contains(style) else { return x }
            return broadcast(mean(x, axis: -1, keepDims: true), to: x.shape)
        }
    }
}
