import SwiftUI

public enum ChamferTheme {
    // 4pt spacing scale
    public static let spaceXS: CGFloat = 4
    public static let spaceSM: CGFloat = 8
    public static let spaceMD: CGFloat = 12
    public static let spaceLG: CGFloat = 16
    public static let spaceXL: CGFloat = 24

    // Radii
    public static let radiusField: CGFloat = 8
    public static let radiusCard: CGFloat = 12
    public static let radiusComposer: CGFloat = 18

    // Readable centered measure for chat & coder prose
    public static let chatMeasure: CGFloat = 740

    // Semantic surfaces
    public static var cardBackground: Color { Color(nsColor: .controlBackgroundColor) }
    public static var subtleBackground: Color { Color(nsColor: .textBackgroundColor) }
    public static var hairline: Color { Color(nsColor: .separatorColor).opacity(0.55) }

    // Comfortable macOS Typography Scale (replaces tiny 10pt macOS .caption/.caption2 defaults)
    public static func pageTitleFont(_ delta: CGFloat = 0) -> Font {
        .system(size: 24 + delta, weight: .semibold)
    }
    public static func titleFont(_ delta: CGFloat = 0) -> Font {
        .system(size: 18 + delta, weight: .semibold)
    }
    public static func headingFont(_ delta: CGFloat = 0) -> Font {
        .system(size: 15.5 + delta, weight: .semibold)
    }
    public static func bodyFont(_ delta: CGFloat = 0, weight: Font.Weight = .regular) -> Font {
        .system(size: 14.5 + delta, weight: weight)
    }
    public static func uiFont(_ delta: CGFloat = 0, weight: Font.Weight = .regular) -> Font {
        .system(size: 13.5 + delta, weight: weight)
    }
    public static func metaFont(_ delta: CGFloat = 0, weight: Font.Weight = .regular) -> Font {
        .system(size: 12 + delta, weight: weight)
    }
    public static func monoFont(_ delta: CGFloat = 0, weight: Font.Weight = .regular) -> Font {
        .system(size: 12.5 + delta, weight: weight, design: .monospaced)
    }

    /// Converts raw `provider/model-slug` strings into concise human-friendly names for pills and headers.
    public static func friendlyModelName(_ raw: String) -> String {
        let lower = raw.lowercased()
        if lower.contains("chamfer-assistant-4b-turbo") { return "Assistant 4B Turbo · EAGLE-3" }
        if lower.contains("chamfer-assistant-4b") { return "Assistant 4B v2" }
        if lower.contains("chamfer-assistant-9b") { return "Assistant 9B v1" }
        if lower.contains("chamfer-assistant-30b") { return "Assistant 30B" }
        if lower.contains("chamfer-qwen3-coder-30b") { return "Coder 30B" }
        if lower.contains("neutrino-2") { return "Neutrino-2 26B" }
        if lower.contains("chamfer-qwen2.5-coder-14b") { return "Coder 14B" }
        if lower.contains("chamfer-qwen3.5-4b") { return "Reasoner 4B" }
        if lower.hasPrefix("ollama/") {
            return "Ollama · " + raw.dropFirst("ollama/".count)
        }
        if lower.hasPrefix("gemini/") {
            return "Gemini · " + raw.dropFirst("gemini/".count)
        }
        if let slash = raw.lastIndex(of: "/") {
            return String(raw[raw.index(after: slash)...])
        }
        return raw
    }

    public struct ActionMeta {
        public let title: String
        public let primaryVerb: String
        public let icon: String
        public let tint: Color
    }

    /// Maps technical snake_case tool names into calm, plain-English macOS labels.
    public static func actionMeta(for toolName: String) -> ActionMeta {
        switch toolName {
        case "gmail_send":
            return ActionMeta(title: "Send Email", primaryVerb: "Send Email", icon: "envelope.fill", tint: .blue)
        case "gmail_reply_thread":
            return ActionMeta(title: "Reply to Email", primaryVerb: "Send Reply", icon: "arrowshape.turn.up.left.fill", tint: .blue)
        case "gmail_create_draft":
            return ActionMeta(title: "Save Email Draft", primaryVerb: "Save Draft", icon: "doc.text.fill", tint: .indigo)
        case "gmail_archive":
            return ActionMeta(title: "Archive Email", primaryVerb: "Archive", icon: "archivebox.fill", tint: .orange)
        case "slack_post_message":
            return ActionMeta(title: "Post to Slack", primaryVerb: "Post Message", icon: "number.square.fill", tint: .purple)
        case "slack_reply_thread":
            return ActionMeta(title: "Reply in Slack Thread", primaryVerb: "Post Reply", icon: "bubble.left.and.bubble.right.fill", tint: .purple)
        case "slack_send_dm":
            return ActionMeta(title: "Send Slack Direct Message", primaryVerb: "Send DM", icon: "paperplane.fill", tint: .purple)
        case "local_notes_save":
            return ActionMeta(title: "Save Local Note", primaryVerb: "Save Note", icon: "note.text", tint: .teal)
        case "macos_reminder_create":
            return ActionMeta(title: "Create Reminder", primaryVerb: "Add Reminder", icon: "checklist", tint: .green)
        default:
            let human = toolName
                .replacingOccurrences(of: "_", with: " ")
                .capitalized
            return ActionMeta(title: human, primaryVerb: "Approve Action", icon: "bolt.shield.fill", tint: .orange)
        }
    }

    /// Friendly description of read-only tool activity for live typing indicators & tool pills.
    public static func friendlyToolSummary(_ toolName: String) -> String {
        switch toolName {
        case "gmail_search": return "Searched Gmail"
        case "gmail_get_message": return "Read Gmail message"
        case "gmail_list_drafts": return "Listed Gmail drafts"
        case "slack_search": return "Searched Slack"
        case "slack_read_channel": return "Read Slack channel"
        case "slack_list_channels": return "Listed Slack channels"
        case "slack_list_users": return "Checked Slack members"
        case "local_contacts_search": return "Looked up Contacts"
        case "local_notes_search": return "Searched Notes"
        case "macos_calendar_events": return "Checked Calendar"
        case "macos_reminders_list": return "Checked Reminders"
        default:
            return toolName.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    /// Formats ISO-8601 timestamps into crisp relative labels (`Just now`, `2m`, `1h`, `Yesterday`, `Dec 24`).
    public static func relativeTime(_ iso: String) -> String {
        let fmtFrac = ISO8601DateFormatter()
        fmtFrac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let fmtPlain = ISO8601DateFormatter()
        fmtPlain.formatOptions = [.withInternetDateTime]

        guard let date = fmtFrac.date(from: iso) ?? fmtPlain.date(from: iso) else {
            return ""
        }
        let secs = Int(Date().timeIntervalSince(date))
        if secs < 45 { return "Now" }
        if secs < 3600 { return "\(max(1, secs / 60))m" }
        if secs < 86400 { return "\(secs / 3600)h" }
        if secs < 172800 { return "Yesterday" }
        let df = DateFormatter()
        df.dateFormat = "MMM d"
        return df.string(from: date)
    }
}

public struct ChamferCardModifier: ViewModifier {
    let cornerRadius: CGFloat

    public func body(content: Content) -> some View {
        content
            .background(ChamferTheme.cardBackground)
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .stroke(ChamferTheme.hairline, lineWidth: 1)
            )
    }
}

public extension View {
    func chamferCard(cornerRadius: CGFloat = ChamferTheme.radiusCard) -> some View {
        modifier(ChamferCardModifier(cornerRadius: cornerRadius))
    }
}

struct ToastOverlay: View {
    @Bindable var ui: AgentUIState

    var body: some View {
        if let msg = ui.toastMessage {
            HStack(spacing: 8) {
                Image(systemName: ui.toastIsError ? "exclamationmark.circle.fill" : "checkmark.circle.fill")
                    .foregroundStyle(ui.toastIsError ? .red : .green)
                Text(msg)
                    .font(.callout)
                    .lineLimit(2)
                Button {
                    ui.toastMessage = nil
                } label: {
                    Image(systemName: "xmark")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(.regularMaterial)
            .clipShape(Capsule())
            .overlay(
                Capsule()
                    .stroke(ChamferTheme.hairline, lineWidth: 1)
            )
            .shadow(color: .black.opacity(0.14), radius: 10, y: 4)
            .padding(18)
            .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }
}
