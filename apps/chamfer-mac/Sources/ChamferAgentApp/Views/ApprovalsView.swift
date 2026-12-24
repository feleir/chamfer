import SwiftUI
import ChamferAgentCore

struct ApprovalsView: View {
    @Bindable var state: AgentAppState

    private var filteredApprovals: [ApprovalRequest] {
        if state.ui.approvalsFilter == 0 {
            return state.approvals.filter { $0.status == .pending }
        }
        return state.approvals.filter { $0.status != .pending }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Approvals")
                        .font(ChamferTheme.pageTitleFont(state.ui.fontDelta))
                    Text("Review and edit any email, Slack post, or sensitive write before Chamfer sends it.")
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                }
                Spacer()

                Picker("Filter", selection: $state.ui.approvalsFilter) {
                    Text("Pending (\(state.pendingApprovals.count))").tag(0)
                    Text("History (\(state.approvals.count - state.pendingApprovals.count))").tag(1)
                }
                .pickerStyle(.segmented)
                .frame(width: 220)

                Button {
                    state.ui.showAuditSheet = true
                } label: {
                    Label("Activity Log", systemImage: "list.bullet.rectangle.portrait")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            if filteredApprovals.isEmpty {
                ContentUnavailableView(
                    state.ui.approvalsFilter == 0 ? "All Caught Up" : "No Past Decisions",
                    systemImage: "checkmark.shield",
                    description: Text(
                        state.ui.approvalsFilter == 0
                            ? "No emails, messages, or writes are waiting for your confirmation."
                            : "Approved, edited, and cancelled actions will appear here."
                    )
                )
            } else {
                ScrollView {
                    LazyVStack(spacing: 14) {
                        ForEach(filteredApprovals) { appr in
                            HumanApprovalCard(state: state, approval: appr, showChatLink: true)
                        }
                    }
                    .frame(maxWidth: ChamferTheme.chatMeasure)
                    .frame(maxWidth: .infinity)
                    .padding(.bottom, 16)
                }
            }
        }
        .padding(24)
        .sheet(isPresented: $state.ui.showAuditSheet) {
            VStack(spacing: 0) {
                HStack {
                    Text("Security & Activity Log")
                        .font(.headline)
                    Spacer()
                    Button("Done") { state.ui.showAuditSheet = false }
                        .keyboardShortcut(.cancelAction)
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
                Divider()
                AuditLogView(state: state)
            }
            .frame(width: 720, height: 520)
        }
    }
}

/// Reusable human-readable approval card rendered BOTH inline inside Chat threads
/// and inside the Approvals workspace queue.
struct HumanApprovalCard: View {
    @Bindable var state: AgentAppState
    let approval: ApprovalRequest
    let showChatLink: Bool

    private var meta: ChamferTheme.ActionMeta {
        ChamferTheme.actionMeta(for: approval.toolName)
    }

    private var isPending: Bool {
        approval.status == .pending
    }

    private var isEmailTool: Bool {
        ["gmail_send", "gmail_reply_thread", "gmail_create_draft"].contains(approval.toolName)
    }

    private var isSlackTool: Bool {
        ["slack_post_message", "slack_reply_thread", "slack_send_dm"].contains(approval.toolName)
    }

    private var isEdited: Bool {
        state.hasApprovalEdits(for: approval)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Card Header
            HStack(spacing: 10) {
                Image(systemName: meta.icon)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(meta.tint)
                    .frame(width: 30, height: 30)
                    .background(meta.tint.opacity(0.14))
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

                VStack(alignment: .leading, spacing: 2) {
                    Text(meta.title)
                        .font(ChamferTheme.headingFont(state.ui.fontDelta))
                    Text(approval.reason)
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }

                Spacer()

                if showChatLink {
                    Button("View in Chat") {
                        state.selectChatThread(approval.goalId)
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                }

                statusBadge
            }

            // Calm security callout when external untrusted data influenced the draft
            if approval.tainted || !approval.injectionWarnings.isEmpty {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "shield.lefthalf.filled.badge.checkmark")
                        .foregroundStyle(approval.injectionWarnings.isEmpty ? Color.orange : Color.red)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(
                            approval.injectionWarnings.isEmpty
                                ? "Drafted after reading external messages — double-check recipients and text before sending."
                                : "Suspicious instructions detected in an external message — verify every field carefully."
                        )
                        .font(ChamferTheme.uiFont(state.ui.fontDelta, weight: .medium))
                        if !approval.taintSources.isEmpty {
                            Text("Sources: \(approval.taintSources.joined(separator: ", "))")
                                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background((approval.injectionWarnings.isEmpty ? Color.orange : Color.red).opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }

            // Structured Human-Editable Fields (Default View — no raw JSON wall!)
            if isEmailTool {
                emailFields
            } else if isSlackTool {
                slackFields
            } else {
                genericFields
            }

            // Advanced Raw JSON (collapsed by default)
            DisclosureGroup(
                "Raw JSON Parameters",
                isExpanded: Binding(
                    get: { state.ui.approvalRawJsonOpen.contains(approval.id) },
                    set: { open in
                        if open {
                            state.ui.approvalRawJsonOpen.insert(approval.id)
                        } else {
                            state.ui.approvalRawJsonOpen.remove(approval.id)
                        }
                    }
                )
            ) {
                TextEditor(
                    text: Binding(
                        get: {
                            state.approvalDraftArgs[approval.id]
                                ?? (approval.editedArgs ?? approval.proposedArgs).prettyJSONString()
                        },
                        set: { state.approvalDraftArgs[approval.id] = $0 }
                    )
                )
                .font(.system(.caption, design: .monospaced))
                .frame(minHeight: 88, maxHeight: 150)
                .disabled(!isPending)
                .padding(4)
                .background(ChamferTheme.subtleBackground)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).stroke(ChamferTheme.hairline, lineWidth: 1))
                .padding(.top, 4)
            }
            .font(.caption)
            .foregroundStyle(.secondary)

            if let parseErr = state.approvalParseErrors[approval.id] {
                Text(parseErr)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            // Pending Actions Row
            if isPending {
                VStack(alignment: .leading, spacing: 10) {
                    TextField(
                        "Optional style note for Memory (e.g. 'Keep replies under 3 sentences')",
                        text: Binding(
                            get: { state.approvalNotes[approval.id] ?? "" },
                            set: { state.approvalNotes[approval.id] = $0 }
                        )
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(ChamferTheme.uiFont(state.ui.fontDelta))

                    HStack(spacing: 10) {
                        Button {
                            Task { await state.submitApprovalSmart(for: approval) }
                        } label: {
                            Label(
                                isEdited ? "Save Edits & \(meta.primaryVerb)" : meta.primaryVerb,
                                systemImage: isEdited ? "pencil.and.outline" : "checkmark"
                            )
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(isEdited ? .blue : .green)

                        Button("Cancel Action", role: .destructive) {
                            let noteRaw = (state.approvalNotes[approval.id] ?? "")
                                .trimmingCharacters(in: .whitespacesAndNewlines)
                            Task {
                                await state.decideApproval(
                                    id: approval.id,
                                    payload: .reject(note: noteRaw.isEmpty ? nil : noteRaw)
                                )
                            }
                        }
                        .buttonStyle(.bordered)

                        Spacer()
                    }
                }
            } else {
                HStack(spacing: 10) {
                    if let note = approval.decisionNote, !note.isEmpty {
                        Text("Note: \(note)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if approval.status == .rejected, let note = approval.decisionNote, !note.isEmpty {
                        Button("Redraft with Feedback") {
                            Task { await state.redraftAfterRejection(goalId: approval.goalId, note: note) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
            }
        }
        .padding(16)
        .chamferCard(cornerRadius: 12)
    }

    @ViewBuilder
    private var statusBadge: some View {
        let (label, color): (String, Color) = {
            switch approval.status {
            case .pending: return ("Needs Review", .orange)
            case .approved: return ("Sent", .green)
            case .editedAndApproved: return ("Edited & Sent", .blue)
            case .rejected: return ("Cancelled", .secondary)
            }
        }()
        Text(label)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(color.opacity(0.15))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }

    private func fieldBinding(_ key: String) -> Binding<String> {
        Binding(
            get: { state.approvalFieldValue(for: approval, key: key) },
            set: { state.setApprovalField(for: approval, key: key, value: $0) }
        )
    }

    private var emailFields: some View {
        VStack(alignment: .leading, spacing: 8) {
            labeledLineField("To", key: "to", placeholder: "recipient@example.com")
            labeledLineField("Subject", key: "subject", placeholder: "Subject")
            labeledBodyField("Message", key: "body")
        }
    }

    private var slackFields: some View {
        VStack(alignment: .leading, spacing: 8) {
            if approval.toolName == "slack_send_dm" {
                labeledLineField("Recipient", key: "user", placeholder: "@handle or User ID")
            } else {
                labeledLineField("Channel", key: "channel", placeholder: "#channel")
            }
            labeledBodyField("Message", key: "text")
        }
    }

    private var genericFields: some View {
        let dict = (approval.editedArgs ?? approval.proposedArgs).stringDictionary ?? [:]
        let keys = dict.keys.sorted()
        return VStack(alignment: .leading, spacing: 8) {
            ForEach(keys, id: \.self) { k in
                let val = state.approvalFieldValue(for: approval, key: k)
                if val.count > 70 || val.contains("\n") {
                    labeledBodyField(k.replacingOccurrences(of: "_", with: " ").capitalized, key: k)
                } else {
                    labeledLineField(k.replacingOccurrences(of: "_", with: " ").capitalized, key: k, placeholder: "")
                }
            }
        }
    }

    private func labeledLineField(_ label: String, key: String, placeholder: String) -> some View {
        HStack(spacing: 10) {
            Text(label)
                .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: 74, alignment: .trailing)
            TextField(placeholder, text: fieldBinding(key))
                .textFieldStyle(.roundedBorder)
                .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                .disabled(!isPending)
        }
    }

    private func labeledBodyField(_ label: String, key: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label)
                .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                .foregroundStyle(.secondary)
            TextEditor(text: fieldBinding(key))
                .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                .lineSpacing(4)
                .frame(minHeight: 92, maxHeight: 180)
                .disabled(!isPending)
                .padding(6)
                .background(ChamferTheme.subtleBackground)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(ChamferTheme.hairline, lineWidth: 1))
        }
    }
}
