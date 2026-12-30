import SwiftUI
import ChamferAgentCore

struct GoalsView: View {
    @Bindable var state: AgentAppState

    private struct StarterPrompt: Identifiable {
        let id: String
        let icon: String
        let title: String
        let subtitle: String
        let prompt: String
        let opensConnections: Bool
    }

    private var starterPrompts: [StarterPrompt] {
        if state.hasLiveExternalConnector || state.config.demoMode {
            return [
                StarterPrompt(
                    id: "invoice",
                    icon: "doc.text.magnifyingglass",
                    title: "Check CloudHost invoice",
                    subtitle: "Cross-check Gmail & Slack #finance-ops",
                    prompt: "Check CloudHost invoice in Gmail and Slack #finance-ops — tell me the amount and status.",
                    opensConnections: false
                ),
                StarterPrompt(
                    id: "triage",
                    icon: "tray.full",
                    title: "Summarize Elena's threads",
                    subtitle: "Extract open action items & deadlines",
                    prompt: "Summarize unread threads from Elena Vance and list open action items.",
                    opensConnections: false
                ),
                StarterPrompt(
                    id: "reply",
                    icon: "envelope.badge",
                    title: "Draft reply to Elena",
                    subtitle: "Prepares a staged email for your review",
                    prompt: "Draft a concise reply to Elena confirming the Jan 6 release freeze works.",
                    opensConnections: false
                ),
                StarterPrompt(
                    id: "calendar",
                    icon: "calendar",
                    title: "Review my schedule",
                    subtitle: "Check upcoming macOS Calendar & Reminders",
                    prompt: "What is on my macOS Calendar and Reminders for the next few days?",
                    opensConnections: false
                )
            ]
        } else {
            return [
                StarterPrompt(
                    id: "calendar",
                    icon: "calendar",
                    title: "Check my Calendar",
                    subtitle: "Look up upcoming macOS Calendar events",
                    prompt: "What is on my macOS Calendar for the next few days?",
                    opensConnections: false
                ),
                StarterPrompt(
                    id: "reminders",
                    icon: "checklist",
                    title: "Review open Reminders",
                    subtitle: "Summarize tasks from macOS Reminders",
                    prompt: "List my open macOS Reminders and highlight what is due soon.",
                    opensConnections: false
                ),
                StarterPrompt(
                    id: "note",
                    icon: "note.text.badge.plus",
                    title: "Save a quick note",
                    subtitle: "Create a structured Markdown note locally",
                    prompt: "Create a local note titled 'Weekly Priorities' with three bullet placeholders.",
                    opensConnections: false
                ),
                StarterPrompt(
                    id: "connect",
                    icon: "cable.connector",
                    title: "Connect Gmail or Slack",
                    subtitle: "Link your accounts or try Sample Data Mode",
                    prompt: "",
                    opensConnections: true
                )
            ]
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if let goal = state.activeGoal {
                // Active Thread Header
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(goal.displayTitle)
                            .font(ChamferTheme.headingFont(state.ui.fontDelta))
                            .lineLimit(1)
                        HStack(spacing: 6) {
                            Text("\(goal.effectiveMessages.count) messages")
                                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                .foregroundStyle(.secondary)
                            if goal.status == .waitingApproval {
                                Text("· Waiting for your approval")
                                    .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                                    .foregroundStyle(.orange)
                            } else if goal.status == .running || state.isSubmittingGoal {
                                Text("· Working locally")
                                    .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    Spacer()
                    if let esc = state.config.escalationModel, !esc.isEmpty {
                        Button {
                            Task { await state.retryActiveGoalSmarter() }
                        } label: {
                            Label("Retry Smarter", systemImage: "sparkles")
                                .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(state.isSubmittingGoal)
                        .help("Re-run the last message using \(ChamferTheme.friendlyModelName(esc))")
                    }
                    Menu {
                        Button("New Chat") {
                            state.startNewChat()
                        }
                        Divider()
                        Button("Delete Conversation", role: .destructive) {
                            Task { await state.deleteGoal(goal.id) }
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.body)
                            .foregroundStyle(.secondary)
                    }
                    .menuStyle(.borderlessButton)
                    .frame(width: 28)
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 12)

                Divider()

                // Chronological Conversation Stream
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 20) {
                            ForEach(goal.effectiveMessages) { msg in
                                ChatMessageRow(state: state, message: msg)
                                    .id(msg.id)
                            }

                            // Inline Pending Approval Cards (no forced tab-yanking!)
                            let pending = state.pendingApprovals(for: goal.id)
                            ForEach(pending) { appr in
                                HumanApprovalCard(state: state, approval: appr, showChatLink: false)
                                    .id("appr-\(appr.id)")
                            }

                            // Optimistic turn + live token-by-token streaming while local MLX generates
                            if state.isSubmittingGoal, let pendingText = state.ui.optimisticUserMessage {
                                UserBubbleView(text: pendingText, delta: state.ui.fontDelta)
                                    .id("optimistic-user")
                                LiveStreamingTurnView(
                                    activityText: state.ui.liveActivityText ?? "Thinking locally…",
                                    steps: state.ui.liveActivityLog,
                                    streamingText: state.ui.streamingResponseText,
                                    liveTokPerSec: state.ui.streamingTokPerSec,
                                    liveTokenCount: state.ui.streamingTokenCount,
                                    delta: state.ui.fontDelta
                                )
                                .id("optimistic-thinking")
                            }

                            Color.clear
                                .frame(height: 12)
                                .id("chat-bottom")
                        }
                        .frame(maxWidth: ChamferTheme.chatMeasure, alignment: .leading)
                        .padding(.horizontal, 24)
                        .padding(.vertical, 20)
                        .frame(maxWidth: .infinity)
                    }
                    .onChange(of: goal.effectiveMessages.count) { _, _ in
                        withAnimation(.easeOut(duration: 0.2)) {
                            proxy.scrollTo("chat-bottom", anchor: .bottom)
                        }
                    }
                    .onChange(of: state.isSubmittingGoal) { _, _ in
                        withAnimation(.easeOut(duration: 0.2)) {
                            proxy.scrollTo("chat-bottom", anchor: .bottom)
                        }
                    }
                    .onChange(of: state.ui.streamingResponseText.count) { _, _ in
                        proxy.scrollTo("chat-bottom", anchor: .bottom)
                    }
                }
            } else if state.isSubmittingGoal, let pendingText = state.ui.optimisticUserMessage {
                // Brand-new conversation just submitted — streams token-by-token live
                ScrollViewReader { proxy in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 20) {
                            UserBubbleView(text: pendingText, delta: state.ui.fontDelta)
                            LiveStreamingTurnView(
                                activityText: state.ui.liveActivityText ?? "Thinking locally…",
                                steps: state.ui.liveActivityLog,
                                streamingText: state.ui.streamingResponseText,
                                liveTokPerSec: state.ui.streamingTokPerSec,
                                liveTokenCount: state.ui.streamingTokenCount,
                                delta: state.ui.fontDelta
                            )
                            Color.clear
                                .frame(height: 12)
                                .id("new-chat-bottom")
                        }
                        .frame(maxWidth: ChamferTheme.chatMeasure, alignment: .leading)
                        .padding(.horizontal, 24)
                        .padding(.vertical, 28)
                        .frame(maxWidth: .infinity)
                    }
                    .onChange(of: state.ui.streamingResponseText.count) { _, _ in
                        proxy.scrollTo("new-chat-bottom", anchor: .bottom)
                    }
                }
            } else {
                // Calm Empty New-Chat Canvas
                ScrollView {
                    VStack(spacing: 26) {
                        Spacer(minLength: 40)

                        VStack(spacing: 10) {
                            ZStack {
                                Circle()
                                    .fill(Color.accentColor.opacity(0.12))
                                    .frame(width: 52, height: 52)
                                Image(systemName: "sparkles")
                                    .font(.title2.weight(.medium))
                                    .foregroundStyle(.tint)
                            }
                            Text("How can I help today?")
                                .font(ChamferTheme.pageTitleFont(state.ui.fontDelta))
                            Text(
                                state.config.demoMode
                                    ? "Sample Data Mode is on — try inbox or Slack prompts safely with built-in demo data."
                                    : "Private on-device assistant. Every external send or post pauses for your review."
                            )
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 520)
                        }

                        LazyVGrid(
                            columns: [
                                GridItem(.flexible(), spacing: 12),
                                GridItem(.flexible(), spacing: 12)
                            ],
                            spacing: 12
                        ) {
                            ForEach(starterPrompts) { item in
                                Button {
                                    if item.opensConnections {
                                        state.selectedTab = .connectors
                                    } else {
                                        Task { await state.sendChatMessage(item.prompt) }
                                    }
                                } label: {
                                    HStack(alignment: .top, spacing: 12) {
                                        Image(systemName: item.icon)
                                            .font(.callout.weight(.medium))
                                            .foregroundStyle(item.opensConnections ? Color.orange : Color.accentColor)
                                            .frame(width: 24, height: 24)
                                            .background(
                                                (item.opensConnections ? Color.orange : Color.accentColor)
                                                    .opacity(0.12)
                                            )
                                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))

                                        VStack(alignment: .leading, spacing: 4) {
                                            Text(item.title)
                                                .font(ChamferTheme.bodyFont(state.ui.fontDelta, weight: .medium))
                                                .foregroundStyle(.primary)
                                            Text(item.subtitle)
                                                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                                .foregroundStyle(.secondary)
                                                .lineLimit(2)
                                        }
                                        Spacer(minLength: 0)
                                    }
                                    .padding(14)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .chamferCard(cornerRadius: 12)
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .frame(maxWidth: 640)

                        Spacer(minLength: 24)
                    }
                    .padding(.horizontal, 24)
                    .frame(maxWidth: .infinity)
                }
            }
        }
        .safeAreaInset(edge: .bottom) {
            ChatComposerBar(state: state)
        }
    }
}

private struct ChatMessageRow: View {
    @Bindable var state: AgentAppState
    let message: GoalMessageRecord

    var body: some View {
        let d = state.ui.fontDelta
        if message.role == "user" {
            UserBubbleView(text: message.content, delta: d)
        } else if message.role == "system" {
            HStack(spacing: 8) {
                Image(systemName: message.content.lowercased().contains("cancelled") ? "xmark.circle" : "checkmark.circle.fill")
                    .foregroundStyle(message.content.lowercased().contains("cancelled") ? Color.secondary : Color.green)
                    .font(ChamferTheme.uiFont(d))
                Text(message.content)
                    .font(ChamferTheme.uiFont(d))
                    .foregroundStyle(.secondary)
                Spacer()
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.65))
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        } else {
            // Assistant turn — frameless readable prose
            VStack(alignment: .leading, spacing: 10) {
                if !message.toolSummaries.isEmpty {
                    let isOpen = state.ui.expandedToolMessageIds.contains(message.id)
                    VStack(alignment: .leading, spacing: 6) {
                        Button {
                            if isOpen {
                                state.ui.expandedToolMessageIds.remove(message.id)
                            } else {
                                state.ui.expandedToolMessageIds.insert(message.id)
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: "wrench.and.screwdriver")
                                    .font(ChamferTheme.metaFont(d))
                                Text("Used \(message.toolSummaries.count) \(message.toolSummaries.count == 1 ? "tool" : "tools")")
                                    .font(ChamferTheme.metaFont(d, weight: .medium))
                                Image(systemName: isOpen ? "chevron.down" : "chevron.right")
                                    .font(ChamferTheme.metaFont(d))
                            }
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Color(nsColor: .controlBackgroundColor))
                            .clipShape(Capsule())
                            .overlay(Capsule().stroke(ChamferTheme.hairline, lineWidth: 1))
                        }
                        .buttonStyle(.plain)

                        if isOpen {
                            VStack(alignment: .leading, spacing: 5) {
                                ForEach(Array(message.toolSummaries.enumerated()), id: \.offset) { _, item in
                                    HStack(spacing: 6) {
                                        Circle()
                                            .fill(Color.secondary.opacity(0.5))
                                            .frame(width: 4, height: 4)
                                        Text(item)
                                            .font(ChamferTheme.metaFont(d))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                            .padding(.leading, 10)
                            .padding(.vertical, 4)
                        }
                    }
                }

                Text(LocalizedStringKey(message.content))
                    .font(ChamferTheme.bodyFont(d))
                    .lineSpacing(5)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)

                if !message.citations.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(message.citations) { cit in
                                let popId = "\(message.id)-\(cit.id)"
                                Button {
                                    state.ui.activeCitationPopoverId =
                                        state.ui.activeCitationPopoverId == popId ? nil : popId
                                } label: {
                                    HStack(spacing: 5) {
                                        Image(systemName: "doc.text")
                                            .font(ChamferTheme.metaFont(d))
                                            .foregroundStyle(.tint)
                                        Text(cit.label)
                                            .font(ChamferTheme.metaFont(d))
                                            .foregroundStyle(.primary)
                                            .lineLimit(1)
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(Color(nsColor: .controlBackgroundColor))
                                    .clipShape(Capsule())
                                    .overlay(Capsule().stroke(ChamferTheme.hairline, lineWidth: 1))
                                }
                                .buttonStyle(.plain)
                                .popover(
                                    isPresented: Binding(
                                        get: { state.ui.activeCitationPopoverId == popId },
                                        set: { open in
                                            if !open && state.ui.activeCitationPopoverId == popId {
                                                state.ui.activeCitationPopoverId = nil
                                            }
                                        }
                                    ),
                                    arrowEdge: .bottom
                                ) {
                                    VStack(alignment: .leading, spacing: 8) {
                                        Text(cit.label)
                                            .font(ChamferTheme.headingFont(d))
                                        Text(cit.source)
                                            .font(ChamferTheme.monoFont(d))
                                            .foregroundStyle(.secondary)
                                        Divider()
                                        Text(cit.snippet.isEmpty ? "Source verified locally." : cit.snippet)
                                            .font(ChamferTheme.uiFont(d))
                                            .foregroundStyle(.primary)
                                            .textSelection(.enabled)
                                    }
                                    .padding(14)
                                    .frame(width: 380, alignment: .leading)
                                }
                            }
                        }
                    }
                }

                // Real measured speed & token telemetry
                if message.tokensPerSec > 0 || message.outputTokens > 0 {
                    HStack(spacing: 10) {
                        if message.tokensPerSec > 0 {
                            Label(
                                String(format: "%.1f tok/s", message.tokensPerSec),
                                systemImage: "gauge.with.dots.needle.67percent"
                            )
                            .foregroundStyle(.secondary)
                        }
                        if message.outputTokens > 0 {
                            Text("\(message.outputTokens) out · \(message.inputTokens) in")
                                .foregroundStyle(.tertiary)
                        }
                        if message.durationMs > 0 {
                            Text(String(format: "%.1fs", Double(message.durationMs) / 1000.0))
                                .foregroundStyle(.tertiary)
                        }
                    }
                    .font(ChamferTheme.metaFont(d).monospacedDigit())
                    .padding(.top, 2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct UserBubbleView: View {
    let text: String
    let delta: CGFloat

    var body: some View {
        HStack {
            Spacer(minLength: 80)
            Text(text)
                .font(ChamferTheme.bodyFont(delta))
                .lineSpacing(4)
                .textSelection(.enabled)
                .padding(.horizontal, 16)
                .padding(.vertical, 11)
                .background(Color.accentColor.opacity(0.16))
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.accentColor.opacity(0.22), lineWidth: 1)
                )
        }
    }
}

private struct LiveStreamingTurnView: View {
    let activityText: String
    let steps: [String]
    let streamingText: String
    let liveTokPerSec: Double
    let liveTokenCount: Int
    let delta: CGFloat

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if !steps.isEmpty || streamingText.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                        Text(streamingText.isEmpty ? activityText : "Streaming response locally…")
                            .font(ChamferTheme.uiFont(delta, weight: .medium))
                            .foregroundStyle(.primary)
                        Spacer()
                        if liveTokPerSec > 0 {
                            Text(String(format: "%.1f tok/s", liveTokPerSec))
                                .font(ChamferTheme.metaFont(delta, weight: .semibold).monospacedDigit())
                                .foregroundStyle(.tint)
                        }
                    }
                    let completedSteps = streamingText.isEmpty ? Array(steps.dropLast()) : steps
                    if !completedSteps.isEmpty {
                        VStack(alignment: .leading, spacing: 3) {
                            ForEach(Array(completedSteps.enumerated()), id: \.offset) { _, step in
                                HStack(spacing: 6) {
                                    Image(systemName: "checkmark.circle.fill")
                                        .font(ChamferTheme.metaFont(delta))
                                        .foregroundStyle(.green)
                                    Text(step)
                                        .font(ChamferTheme.metaFont(delta))
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }
                        }
                        .padding(.leading, 22)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .chamferCard(cornerRadius: 10)
            }

            if !streamingText.isEmpty {
                Text(LocalizedStringKey(streamingText))
                    .font(ChamferTheme.bodyFont(delta))
                    .lineSpacing(5)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)

                if liveTokenCount > 0 {
                    HStack(spacing: 8) {
                        if liveTokPerSec > 0 {
                            Label(
                                String(format: "%.1f tok/s", liveTokPerSec),
                                systemImage: "gauge.with.dots.needle.67percent"
                            )
                        }
                        Text("\(liveTokenCount) tokens…")
                    }
                    .font(ChamferTheme.metaFont(delta).monospacedDigit())
                    .foregroundStyle(.secondary)
                }
            }
        }
    }
}

private struct ChatComposerBar: View {
    @Bindable var state: AgentAppState

    private var placeholder: String {
        if let g = state.activeGoal {
            if g.status == .waitingApproval {
                return "Reply to revise the draft, or approve the action above…"
            }
            return "Reply in this conversation…"
        }
        return "Message Chamfer…"
    }

    private var canSend: Bool {
        !state.isSubmittingGoal
            && !state.goalPromptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(spacing: 6) {
            HStack(alignment: .bottom, spacing: 10) {
                TextField(placeholder, text: $state.goalPromptText, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                    .lineLimit(1...6)
                    .disabled(state.isSubmittingGoal)
                    .onSubmit {
                        submitCurrent()
                    }
                    .padding(.vertical, 6)
                    .padding(.leading, 6)

                Button {
                    submitCurrent()
                } label: {
                    Group {
                        if state.isSubmittingGoal {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "arrow.up")
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(.white)
                        }
                    }
                    .frame(width: 30, height: 30)
                    .background(canSend ? Color.accentColor : Color.secondary.opacity(0.3))
                    .clipShape(Circle())
                }
                .buttonStyle(.plain)
                .disabled(!canSend)
                .help("Send message (Return)")
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color(nsColor: .textBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: ChamferTheme.radiusComposer, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: ChamferTheme.radiusComposer, style: .continuous)
                    .stroke(ChamferTheme.hairline, lineWidth: 1)
            )
            .frame(maxWidth: ChamferTheme.chatMeasure)

            Text("Runs locally on Apple Silicon · Return to send")
                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 24)
        .padding(.top, 10)
        .padding(.bottom, 14)
        .frame(maxWidth: .infinity)
        .background(.bar)
    }

    private func submitCurrent() {
        guard canSend else { return }
        let txt = state.goalPromptText
        state.goalPromptText = ""
        Task { await state.sendChatMessage(txt) }
    }
}
