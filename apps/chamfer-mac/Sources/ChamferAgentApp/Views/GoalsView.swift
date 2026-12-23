import SwiftUI
import ChamferAgentCore

struct GoalsView: View {
    @Bindable var state: AgentAppState

    private let quickSuggestions = [
        "Check CloudHost invoice in Gmail and Slack #finance-ops — tell me the amount and status.",
        "Summarize unread threads from Elena Vance and list open action items.",
        "Draft a concise reply to Elena confirming the Jan 6 release freeze works."
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Quick Command Bar
            VStack(alignment: .leading, spacing: 8) {
                Text("Goal Command Bar")
                    .font(.title2.bold())
                HStack(spacing: 8) {
                    TextField("Tell Chamfer Agent what to research, triage, or prepare...", text: $state.goalPromptText)
                        .textFieldStyle(.roundedBorder)
                        .font(.body)
                        .disabled(state.isSubmittingGoal)
                        .onSubmit { runCurrentPrompt() }

                    Button {
                        runCurrentPrompt()
                    } label: {
                        if state.isSubmittingGoal {
                            ProgressView()
                                .controlSize(.small)
                                .frame(width: 60)
                        } else {
                            Label("Run Goal", systemImage: "paperplane.fill")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.isSubmittingGoal || state.goalPromptText.trimmingCharacters(in: .whitespaces).isEmpty)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(quickSuggestions, id: \.self) { suggestion in
                            Button(suggestion) {
                                state.goalPromptText = suggestion
                            }
                            .font(.caption)
                            .buttonStyle(.bordered)
                        }
                    }
                }
            }
            .padding()
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 10))

            // Goal Timeline
            if state.goals.isEmpty {
                ContentUnavailableView(
                    "No Goals Yet",
                    systemImage: "sparkles",
                    description: Text("Submit a personal goal above. Read-only Gmail & Slack lookups run autonomously; all sends and posts pause in the Approval Queue.")
                )
            } else {
                ScrollView {
                    LazyVStack(spacing: 12) {
                        ForEach(state.goals) { goal in
                            GoalCard(
                                goal: goal,
                                isExpanded: Binding(
                                    get: { state.expandedGoalIds.contains(goal.id) },
                                    set: { open in
                                        if open {
                                            state.expandedGoalIds.insert(goal.id)
                                        } else {
                                            state.expandedGoalIds.remove(goal.id)
                                        }
                                    }
                                ),
                                onOpenApprovals: { state.selectedTab = .approvals }
                            )
                        }
                    }
                }
            }
        }
        .padding()
    }

    private func runCurrentPrompt() {
        let p = state.goalPromptText
        state.goalPromptText = ""
        Task { await state.submitGoal(p) }
    }
}

private struct GoalCard: View {
    let goal: GoalRecord
    @Binding var isExpanded: Bool
    let onOpenApprovals: () -> Void

    private var statusColor: Color {
        switch goal.status {
        case .completed: return .green
        case .waitingApproval: return .orange
        case .running: return .blue
        case .failed: return .red
        case .cancelled: return .secondary
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(goal.prompt)
                        .font(.headline)
                    Text(goal.createdAt)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Text(goal.status.displayLabel)
                    .font(.caption.bold())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(statusColor.opacity(0.18))
                    .foregroundStyle(statusColor)
                    .clipShape(Capsule())
            }

            if let resp = goal.finalResponse, !resp.isEmpty {
                Text(resp)
                    .font(.body)
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            if goal.status == .waitingApproval {
                Button("Review Staged Action in Approval Queue") {
                    onOpenApprovals()
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
            }

            if !goal.citations.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Citations (\(goal.citations.count))")
                        .font(.caption.bold())
                        .foregroundStyle(.secondary)
                    ForEach(goal.citations) { cit in
                        HStack(alignment: .top, spacing: 6) {
                            Image(systemName: "link")
                                .font(.caption2)
                                .foregroundStyle(.blue)
                            Text("[\(cit.source)] \(cit.label)")
                                .font(.caption.monospaced())
                        }
                    }
                }
            }

            if !goal.steps.isEmpty {
                DisclosureGroup("Execution Timeline (\(goal.steps.count) steps)", isExpanded: $isExpanded) {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(goal.steps) { step in
                            HStack(alignment: .top, spacing: 8) {
                                Text("#\(step.stepIndex)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                Text(step.summary)
                                    .font(.caption)
                                    .foregroundStyle(.primary)
                            }
                        }
                    }
                    .padding(.top, 4)
                }
                .font(.caption)
            }
        }
        .padding(14)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}
