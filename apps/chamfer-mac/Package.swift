// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "ChamferAgent",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "ChamferAgentCore", targets: ["ChamferAgentCore"]),
        .executable(name: "ChamferAgentApp", targets: ["ChamferAgentApp"])
    ],
    targets: [
        .target(
            name: "ChamferAgentCore",
            path: "Sources/ChamferAgentCore"
        ),
        .executableTarget(
            name: "ChamferAgentApp",
            dependencies: ["ChamferAgentCore"],
            path: "Sources/ChamferAgentApp"
        ),
        .testTarget(
            name: "ChamferAgentCoreTests",
            dependencies: ["ChamferAgentCore"],
            path: "Tests/ChamferAgentCoreTests"
        )
    ]
)
