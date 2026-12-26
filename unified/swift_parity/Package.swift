// swift-tools-version: 5.10
import PackageDescription

// The app's own UniGen.swift (symlinked), checked against PyTorch's reference outputs. Build and run: see run.sh
let package = Package(
    name: "parity",
    platforms: [.macOS(.v14)],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1")],
    targets: [.executableTarget(name: "parity", dependencies: [
        .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift"),
    ])]
)
