import SwiftUI
import ChamferAgentCore

struct MemoryDreamView: View {
    @Bindable var state: AgentAppState

    private let domains = ["email", "slack", "general", "contacts", "scheduling"]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // Personal Dreaming Dashboard
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Personal Dreaming (NREM / REM)")
                                .font(.title2.bold())
                            Text("Learns your writing style and approval edits locally into compact memory rules (NREM) and ORPO training pairs (REM) — zero cloud telemetry.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button {
                            Task { await state.runDreamPass() }
                        } label: {
                            if state.isRunningDream {
                                ProgressView().controlSize(.small)
                            } else {
                                Label("Run Dream Pass Now", systemImage: "moon.stars.fill")
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(state.isRunningDream)
                    }

                    if let stats = state.dreamStats {
                        HStack(spacing: 16) {
                            StatPill(title: "Semantic Rules", value: "\(stats.totalSemanticFacts)")
                            StatPill(title: "Episodic Events", value: "\(stats.totalEpisodicEntries)")
                            StatPill(title: "Undreamed Edits", value: "\(stats.undreamedPreferenceEpisodes)")
                            StatPill(title: "ORPO Pairs Ready", value: "\(stats.editedOrpoPairsAvailable)")
                            StatPill(title: "Dream Runs", value: "\(stats.totalDreamRuns)")
                        }
                    }

                    if let receipt = state.lastDreamReceipt {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Last Dream Pass: \(receipt.summary)")
                                .font(.caption.bold())
                            if let path = receipt.orpoExportPath {
                                Text("ORPO Export: \(path)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.purple.opacity(0.10))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                // Memory Vault (Inspectable & Deletable Semantic Facts)
                VStack(alignment: .leading, spacing: 10) {
                    Text("Memory Vault — Active Preferences & Rules")
                        .font(.headline)

                    HStack(spacing: 8) {
                        Picker("Domain", selection: $state.newMemoryDomain) {
                            ForEach(domains, id: \.self) { d in
                                Text(d).tag(d)
                            }
                        }
                        .frame(width: 120)

                        TextField("Add a personal preference (e.g. 'Keep vendor emails concise and direct')", text: $state.newMemoryFactText)
                            .textFieldStyle(.roundedBorder)

                        Button("Add Rule") {
                            let txt = state.newMemoryFactText
                            let dom = state.newMemoryDomain
                            state.newMemoryFactText = ""
                            Task { await state.addSemanticFact(domain: dom, factText: txt) }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(state.newMemoryFactText.trimmingCharacters(in: .whitespaces).isEmpty)
                    }

                    if state.facts.isEmpty {
                        Text("No semantic rules yet. Add one above or edit an item in the Approval Queue and run a Dream Pass.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(state.facts) { fact in
                            HStack(alignment: .top) {
                                Text(fact.domain)
                                    .font(.caption2.bold().monospaced())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.blue.opacity(0.15))
                                    .foregroundStyle(.blue)
                                    .clipShape(Capsule())
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(fact.factText)
                                        .font(.callout)
                                    Text("source: \(fact.source) · ~\(fact.tokenCount) tok · confidence \(Int(fact.confidence * 100))%")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button(role: .destructive) {
                                    Task { await state.deleteSemanticFact(id: fact.id) }
                                } label: {
                                    Image(systemName: "trash")
                                }
                                .buttonStyle(.borderless)
                                .help("Delete memory rule")
                            }
                            .padding(.vertical, 4)
                            Divider()
                        }
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                // Recent Episodic Memory
                VStack(alignment: .leading, spacing: 8) {
                    Text("Recent Episodic Memory (\(state.episodes.count))")
                        .font(.headline)
                    ForEach(state.episodes.prefix(8)) { ep in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(ep.title)
                                    .font(.caption.bold())
                                Spacer()
                                Text(ep.source)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Text(ep.content)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                        .padding(.vertical, 4)
                        Divider()
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
            .padding()
        }
    }
}

struct AuditLogView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Security & Action Audit Log")
                .font(.title2.bold())
            Text("Immutable local SQLite ledger of every tool execution, taint elevation, approval decision, and Dream pass.")
                .font(.caption)
                .foregroundStyle(.secondary)

            if state.auditEntries.isEmpty {
                ContentUnavailableView("No Audit Events", systemImage: "list.bullet.rectangle.portrait")
            } else {
                List(state.auditEntries) { entry in
                    HStack(alignment: .top, spacing: 10) {
                        Circle()
                            .fill(entry.tainted ? Color.red : Color.green)
                            .frame(width: 8, height: 8)
                            .padding(.top, 5)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(entry.eventType)
                                    .font(.caption.bold().monospaced())
                                if let tool = entry.toolName {
                                    Text(tool)
                                        .font(.caption.monospaced())
                                        .foregroundStyle(.blue)
                                }
                                if let tier = entry.riskTier {
                                    Text("[\(tier)]")
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Text(entry.createdAt)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Text(entry.detail)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .listStyle(.inset)
            }
        }
        .padding()
    }
}

private struct StatPill: View {
    let title: String
    let value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value)
                .font(.title3.bold().monospacedDigit())
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color(nsColor: .textBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}
