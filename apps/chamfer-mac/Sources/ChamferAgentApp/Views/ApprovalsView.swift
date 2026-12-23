import SwiftUI
import ChamferAgentCore

struct ApprovalsView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Action Approval Queue")
                        .font(.title2.bold())
                    Text("Structural safety gate: every external send/post or tainted write pauses here. Your edits automatically teach Personal Dreaming.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Text("\(state.pendingApprovals.count) pending")
                    .font(.caption.bold())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(Color.orange.opacity(0.18))
                    .foregroundStyle(.orange)
                    .clipShape(Capsule())
            }

            if state.approvals.isEmpty {
                ContentUnavailableView(
                    "Approval Queue Clear",
                    systemImage: "checkmark.shield",
                    description: Text("No external writes or tainted actions are waiting for review.")
                )
            } else {
                ScrollView {
                    LazyVStack(spacing: 12) {
                        ForEach(state.approvals) { appr in
                            ApprovalCard(
                                approval: appr,
                                argsText: Binding(
                                    get: {
                                        state.approvalDraftArgs[appr.id]
                                            ?? (appr.editedArgs ?? appr.proposedArgs).prettyJSONString()
                                    },
                                    set: { state.approvalDraftArgs[appr.id] = $0 }
                                ),
                                noteText: Binding(
                                    get: { state.approvalNotes[appr.id] ?? "" },
                                    set: { state.approvalNotes[appr.id] = $0 }
                                ),
                                parseError: Binding(
                                    get: { state.approvalParseErrors[appr.id] },
                                    set: { state.approvalParseErrors[appr.id] = $0 }
                                )
                            ) { payload in
                                Task { await state.decideApproval(id: appr.id, payload: payload) }
                            }
                        }
                    }
                }
            }
        }
        .padding()
    }
}

private struct ApprovalCard: View {
    let approval: ApprovalRequest
    @Binding var argsText: String
    @Binding var noteText: String
    @Binding var parseError: String?
    let onDecide: (ApprovalDecisionPayload) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(approval.toolName)
                    .font(.headline.monospaced())
                Text(approval.riskTier.displayLabel)
                    .font(.caption.bold())
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(riskColor.opacity(0.18))
                    .foregroundStyle(riskColor)
                    .clipShape(Capsule())
                if approval.tainted {
                    Label("Tainted by External Data", systemImage: "exclamationmark.shield.fill")
                        .font(.caption.bold())
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.red.opacity(0.18))
                        .foregroundStyle(.red)
                        .clipShape(Capsule())
                }
                Spacer()
                Text(approval.status.rawValue.replacingOccurrences(of: "_", with: " ").capitalized)
                    .font(.caption.bold())
                    .foregroundStyle(approval.status == .pending ? .orange : .secondary)
            }

            Text(approval.reason)
                .font(.caption)
                .foregroundStyle(.secondary)

            if !approval.injectionWarnings.isEmpty {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.octagon.fill")
                        .foregroundStyle(.red)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Prompt-Injection Warning Detected in Untrusted Sources")
                            .font(.caption.bold())
                            .foregroundStyle(.red)
                        Text("Signatures: \(approval.injectionWarnings.joined(separator: ", ")) · Sources: \(approval.taintSources.joined(separator: ", "))")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.red.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 6))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(approval.status == .pending ? "Editable Tool Arguments (JSON)" : "Final Tool Arguments")
                    .font(.caption.bold())
                    .foregroundStyle(.secondary)
                TextEditor(text: $argsText)
                    .font(.system(.caption, design: .monospaced))
                    .frame(minHeight: 96, maxHeight: 170)
                    .disabled(approval.status != .pending)
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(Color.secondary.opacity(0.25), lineWidth: 1)
                    )
            }

            if let parseError {
                Text(parseError)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            if approval.status == .pending {
                TextField("Optional feedback note for Personal Dreaming (e.g. 'Keep replies under 3 sentences')", text: $noteText)
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)

                HStack(spacing: 10) {
                    Button("Approve As-Is") {
                        onDecide(.approve(note: noteText.isEmpty ? nil : noteText))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)

                    Button("Edit & Approve") {
                        do {
                            let parsed = try JSONValue.parse(jsonString: argsText)
                            parseError = nil
                            onDecide(.edit(editedArgs: parsed, note: noteText.isEmpty ? nil : noteText))
                        } catch {
                            parseError = "Invalid JSON: \(error.localizedDescription)"
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.blue)

                    Spacer()

                    Button("Reject", role: .destructive) {
                        onDecide(.reject(note: noteText.isEmpty ? nil : noteText))
                    }
                    .buttonStyle(.bordered)
                }
            } else if let note = approval.decisionNote, !note.isEmpty {
                Text("Decision note: \(note)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(14)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private var riskColor: Color {
        switch approval.riskTier {
        case .readOnly: return .green
        case .localWrite: return .blue
        case .externalWrite: return .orange
        case .destructive: return .red
        }
    }
}
