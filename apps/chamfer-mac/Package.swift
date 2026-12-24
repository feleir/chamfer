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
            name: "CChamferAgentd",
            path: "Sources/CChamferAgentd",
            publicHeadersPath: "include"
        ),
        .target(
            name: "ChamferAgentCore",
            path: "Sources/ChamferAgentCore"
        ),
        .executableTarget(
            name: "ChamferAgentApp",
            dependencies: ["ChamferAgentCore", "CChamferAgentd"],
            path: "Sources/ChamferAgentApp",
            linkerSettings: [
                .unsafeFlags(["-L../../target/release", "-lchamfer_agentd"]),
                .linkedFramework("Security"),
                .linkedFramework("SystemConfiguration"),
                .linkedFramework("CoreFoundation"),
                .linkedLibrary("iconv"),
                .linkedLibrary("z")
            ]
        ),
        .testTarget(
            name: "ChamferAgentCoreTests",
            dependencies: ["ChamferAgentCore"],
            path: "Tests/ChamferAgentCoreTests"
        )
    ]
)
