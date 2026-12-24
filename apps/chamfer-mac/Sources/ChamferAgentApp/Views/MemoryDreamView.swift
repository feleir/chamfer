import SwiftUI
import ChamferAgentCore

struct MemoryDreamView: View {
    @Bindable var state: AgentAppState

    private let domains = ["email", "slack", "general", "contacts", "scheduling"]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                // Header & Dream Pass Trigger
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Memory & Personalization")
                            .font(ChamferTheme.pageTitleFont(state.ui.fontDelta))
                        Text("Chamfer learns your writing style and approval edits locally on your Mac — zero cloud telemetry.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        Task { await state.runDreamPass() }
                    } label: {
                        if state.isRunningDream {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("Run Dream Pass", systemImage: "moon.stars.fill")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.isRunningDream)
                }

                // 3 Calm Human Metrics
                if let stats = state.dreamStats {
                    HStack(spacing: 12) {
                        MetricCard(
                            title: "Active Preferences",
                            value: "\(stats.totalSemanticFacts)",
                            icon: "sparkles",
                            tint: .blue
                        )
                        MetricCard(
                            title: "New Edits Ready to Learn",
                            value: "\(stats.undreamedPreferenceEpisodes)",
                            icon: "moon.stars",
                            tint: .purple
                        )
                        MetricCard(
                            title: "Saved Context Entries",
                            value: "\(stats.totalEpisodicEntries)",
                            icon: "book.closed",
                            tint: .teal
                        )
                    }
                }

                if let receipt = state.lastDreamReceipt {
                    HStack(spacing: 10) {
                        Image(systemName: "moon.stars.fill")
                            .foregroundStyle(.purple)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Latest Dream Pass")
                                .font(.caption.weight(.semibold))
                            Text(receipt.summary)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                    .padding(12)
                    .background(Color.purple.opacity(0.09))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                // Active Preferences Vault
                VStack(alignment: .leading, spacing: 12) {
                    Text("Active Preferences")
                        .font(ChamferTheme.headingFont(state.ui.fontDelta))

                    HStack(spacing: 8) {
                        Picker("Category", selection: $state.newMemoryDomain) {
                            ForEach(domains, id: \.self) { d in
                                Text(d.capitalized).tag(d)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 124)

                        TextField("Add a preference (e.g. 'Keep vendor emails brief and direct')", text: $state.newMemoryFactText)
                            .textFieldStyle(.roundedBorder)
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .onSubmit { addRule() }

                        Button("Add") { addRule() }
                            .buttonStyle(.borderedProminent)
                            .disabled(state.newMemoryFactText.trimmingCharacters(in: .whitespaces).isEmpty)
                    }

                    if state.facts.isEmpty {
                        Text("No preferences saved yet. Add one above, or edit a drafted email/message in Approvals and run a Dream Pass.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                            .padding(.vertical, 4)
                    } else {
                        VStack(spacing: 0) {
                            ForEach(Array(state.facts.enumerated()), id: \.element.id) { idx, fact in
                                HStack(alignment: .top, spacing: 10) {
                                    Text(fact.domain.capitalized)
                                        .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .semibold))
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 3)
                                        .background(Color.accentColor.opacity(0.14))
                                        .foregroundStyle(.tint)
                                        .clipShape(Capsule())
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(fact.factText)
                                            .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                                        Text("\(fact.source.replacingOccurrences(of: "_", with: " ").capitalized) · \(Int(fact.confidence * 100))% confidence")
                                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    Button(role: .destructive) {
                                        Task { await state.deleteSemanticFact(id: fact.id) }
                                    } label: {
                                        Image(systemName: "trash")
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.borderless)
                                    .help("Remove preference")
                                }
                                .padding(.vertical, 8)

                                if idx < state.facts.count - 1 {
                                    Divider()
                                }
                            }
                        }
                    }
                }
                .padding(16)
                .chamferCard()

                // Recent Context Memory
                if !state.episodes.isEmpty {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Recent Remembered Context")
                            .font(.headline)
                        ForEach(Array(state.episodes.prefix(6).enumerated()), id: \.element.id) { idx, ep in
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text(ep.title)
                                        .font(.callout.weight(.medium))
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
                            if idx < min(state.episodes.count, 6) - 1 {
                                Divider()
                            }
                        }
                    }
                    .padding(16)
                    .chamferCard()
                }

                // Advanced Local Fine-Tuning / ORPO Disclosure
                if let stats = state.dreamStats {
                    DisclosureGroup("Advanced: Local Personal Dreaming & ORPO Export", isExpanded: $state.ui.showAdvancedOrpo) {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Dream Passes Completed: \(stats.totalDreamRuns)")
                            Text("Edited ORPO Training Pairs Ready: \(stats.editedOrpoPairsAvailable)")
                            if let path = state.lastDreamReceipt?.orpoExportPath {
                                Text("Latest Export: \(path)")
                                    .font(.caption2.monospaced())
                                    .textSelection(.enabled)
                            }
                        }
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.top, 6)
                    }
                    .font(.callout.weight(.medium))
                    .padding(16)
                    .chamferCard()
                }
            }
            .frame(maxWidth: ChamferTheme.chatMeasure)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }

    private func addRule() {
        let txt = state.newMemoryFactText
        let dom = state.newMemoryDomain
        state.newMemoryFactText = ""
        Task { await state.addSemanticFact(domain: dom, factText: txt) }
    }
}

struct AuditLogView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if state.auditEntries.isEmpty {
                ContentUnavailableView(
                    "No Activity Recorded Yet",
                    systemImage: "list.bullet.rectangle.portrait",
                    description: Text("Every tool lookup, approval decision, and Dream pass is logged locally in SQLite.")
                )
            } else {
                List(state.auditEntries) { entry in
                    HStack(alignment: .top, spacing: 10) {
                        Circle()
                            .fill(entry.tainted ? Color.orange : Color.green)
                            .frame(width: 7, height: 7)
                            .padding(.top, 5)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(entry.eventType.replacingOccurrences(of: "_", with: " ").capitalized)
                                    .font(.caption.weight(.semibold))
                                if let tool = entry.toolName {
                                    Text(tool)
                                        .font(.caption.monospaced())
                                        .foregroundStyle(.blue)
                                }
                                Spacer()
                                Text(ChamferTheme.relativeTime(entry.createdAt))
                                    .font(.caption2)
                                    .foregroundStyle(.tertiary)
                            }
                            Text(entry.detail)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 2)
                }
                .listStyle(.inset)
            }
        }
        .padding(14)
    }
}

private struct MetricCard: View {
    let title: String
    let value: String
    let icon: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Image(systemName: icon)
                    .foregroundStyle(tint)
                Spacer()
            }
            Text(value)
                .font(.title2.weight(.semibold).monospacedDigit())
            Text(title)
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .chamferCard()
    }
}
