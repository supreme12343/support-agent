//! Support ticket agent (deterministic rules + built-in KB, offline, no LLM).
//! Classifies the issue, scores sentiment/urgency, looks up knowledge-base
//! articles by keyword overlap, decides on escalation, and drafts a response
//! for a human to review. It never sends anything.

use std::collections::{BTreeSet, VecDeque};
use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::sync::OnceLock;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Ticket {
    id: String,
    customer: String,
    subject: String,
    body: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Issue {
    Billing,
    Login,
    Bug,
    FeatureRequest,
    Shipping,
    Account,
    Other,
}

impl Issue {
    fn label(&self) -> &'static str {
        match self {
            Issue::Billing => "billing",
            Issue::Login => "login/access",
            Issue::Bug => "bug",
            Issue::FeatureRequest => "feature request",
            Issue::Shipping => "shipping",
            Issue::Account => "account",
            Issue::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sentiment {
    Negative,
    Neutral,
    Positive,
}

impl Sentiment {
    fn label(&self) -> &'static str {
        match self {
            Sentiment::Negative => "negative",
            Sentiment::Neutral => "neutral",
            Sentiment::Positive => "positive",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Urgency {
    Low,
    Medium,
    High,
    Critical,
}

impl Urgency {
    fn label(&self) -> &'static str {
        match self {
            Urgency::Low => "low",
            Urgency::Medium => "medium",
            Urgency::High => "high",
            Urgency::Critical => "critical",
        }
    }
}

#[derive(Debug)]
struct KbArticle {
    id: &'static str,
    title: &'static str,
    keywords: &'static [&'static str],
    answer: &'static str,
}

const KB: &[KbArticle] = &[
    KbArticle {
        id: "KB-101",
        title: "Resetting a forgotten password",
        keywords: &["password", "forgot", "reset", "login", "sign in", "locked out"],
        answer: "Use 'Forgot password' on the sign-in page; the reset link expires after 30 minutes. Check spam if it does not arrive.",
    },
    KbArticle {
        id: "KB-102",
        title: "Updating payment method / failed payment",
        keywords: &["payment", "card", "charged", "invoice", "billing", "refund", "subscription"],
        answer: "Update your card under Settings > Billing, then retry the payment. Refunds for duplicate charges are issued within 5 business days.",
    },
    KbArticle {
        id: "KB-103",
        title: "App crashes on startup",
        keywords: &["crash", "crashes", "freeze", "not opening", "error", "bug", "broken"],
        answer: "Update to the latest version, clear the app cache, and restart. If it still crashes, send the version number and device model.",
    },
    KbArticle {
        id: "KB-104",
        title: "Tracking a delivery",
        keywords: &["delivery", "shipping", "package", "tracking", "arrive", "order status", "late"],
        answer: "Tracking updates appear within 24 hours of dispatch. If tracking has not moved for 3 days, we can open a carrier investigation.",
    },
    KbArticle {
        id: "KB-105",
        title: "Changing account email or deleting an account",
        keywords: &["change email", "delete account", "close account", "account settings", "username"],
        answer: "Change your email under Settings > Account (confirmation required). Account deletion is permanent and completes within 7 days.",
    },
    KbArticle {
        id: "KB-106",
        title: "Requesting a new feature",
        keywords: &["feature", "add support", "would be nice", "suggestion", "dark mode", "integration"],
        answer: "Feature requests are reviewed monthly. Upvoting an existing request helps us prioritise; we cannot promise dates.",
    },
];

const ISSUE_RULES: &[(Issue, &[&str])] = &[
    (Issue::Login, &["password", "login", "log in", "sign in", "locked out", "two-factor", "2fa"]),
    (Issue::Billing, &["invoice", "charged", "refund", "payment", "billing", "subscription", "price"]),
    (Issue::Shipping, &["delivery", "shipping", "package", "tracking", "parcel", "arrive"]),
    (Issue::FeatureRequest, &["feature", "would be nice", "please add", "suggestion", "dark mode"]),
    (Issue::Account, &["delete account", "change email", "close account", "username", "account settings"]),
    (Issue::Bug, &["crash", "error", "bug", "broken", "freeze", "not working", "glitch"]),
];

const NEGATIVE: &[&str] = &[
    "angry", "frustrated", "terrible", "awful", "worst", "hate", "useless", "ridiculous",
    "unacceptable", "disappointed", "furious", "annoyed", "stupid", "never again",
];

const POSITIVE: &[&str] = &[
    "thanks", "thank you", "great", "love", "excellent", "happy", "awesome", "appreciate",
    "wonderful", "please",
];

const URGENCY_WEIGHTED: &[(&str, i32, &str)] = &[
    ("urgent", 3, "says urgent"),
    ("asap", 3, "says ASAP"),
    ("immediately", 3, "says immediately"),
    ("cannot work", 3, "blocked from working"),
    ("can't work", 3, "blocked from working"),
    ("locked out", 2, "locked out"),
    ("charged twice", 3, "charged twice"),
    ("double charged", 3, "double charged"),
    ("data loss", 4, "possible data loss"),
    ("lost my data", 4, "possible data loss"),
    ("security", 2, "security mentioned"),
    ("today", 1, "mentions today"),
    ("deadline", 2, "mentions a deadline"),
    ("still waiting", 1, "waiting on us"),
    ("second time", 1, "repeat contact"),
    ("third time", 2, "repeat contact"),
];

const ESCALATE_NEEDLES: &[&str] = &["charged twice", "data loss", "security"];

/// Every needle the rules look for, in a fixed registry order:
/// issue rules, sentiment, urgency, KB keywords, escalation needles.
/// `resolve` slices the `found` flags in exactly this order.
fn all_needles() -> impl Iterator<Item = &'static str> {
    ISSUE_RULES
        .iter()
        .flat_map(|(_, needles)| needles.iter().copied())
        .chain(NEGATIVE.iter().copied())
        .chain(POSITIVE.iter().copied())
        .chain(URGENCY_WEIGHTED.iter().map(|(needle, _, _)| *needle))
        .chain(KB.iter().flat_map(|a| a.keywords.iter().copied()))
        .chain(ESCALATE_NEEDLES.iter().copied())
}

/// Aho-Corasick automaton over all needles, so a ticket is scanned once
/// instead of once per needle (~118 `contains` scans). Needles only use
/// a-z, space, `'`, `-` and `2`, hence the 30-symbol alphabet; any other
/// byte cannot be part of a match and resets to the root state.
struct Matcher {
    goto: Vec<[i32; 30]>,
    out: Vec<Vec<u16>>,
    total: usize,
}

fn byte_idx(b: u8) -> Option<usize> {
    match b {
        b'a'..=b'z' => Some((b - b'a') as usize),
        b' ' => Some(26),
        b'\'' => Some(27),
        b'-' => Some(28),
        b'2' => Some(29),
        _ => None,
    }
}

fn matcher() -> &'static Matcher {
    static MATCHER: OnceLock<Matcher> = OnceLock::new();
    MATCHER.get_or_init(|| {
        let mut goto: Vec<[i32; 30]> = vec![[-1; 30]];
        let mut out: Vec<Vec<u16>> = vec![Vec::new()];
        let mut total = 0u16;
        for needle in all_needles() {
            let mut state = 0usize;
            for &b in needle.as_bytes() {
                let c = byte_idx(b).expect("needle byte outside alphabet");
                if goto[state][c] < 0 {
                    goto[state][c] = goto.len() as i32;
                    goto.push([-1; 30]);
                    out.push(Vec::new());
                }
                state = goto[state][c] as usize;
            }
            out[state].push(total);
            total += 1;
        }
        // Failure links (BFS), filling missing transitions with the goto
        // target so scanning is one table lookup per byte.
        let mut fail = vec![0usize; goto.len()];
        let mut queue: VecDeque<usize> = VecDeque::new();
        for c in 0..30 {
            let child = goto[0][c];
            if child >= 0 {
                queue.push_back(child as usize);
            } else {
                goto[0][c] = 0;
            }
        }
        while let Some(r) = queue.pop_front() {
            for c in 0..30 {
                let child = goto[r][c];
                if child >= 0 {
                    let child = child as usize;
                    fail[child] = goto[fail[r]][c] as usize;
                    let inherited = out[fail[child]].clone();
                    out[child].extend(inherited);
                    queue.push_back(child);
                } else {
                    goto[r][c] = goto[fail[r]][c];
                }
            }
        }
        Matcher { goto, out, total: total as usize }
    })
}

/// Scan `parts` (as if concatenated) once, case-insensitively for ASCII.
/// Returns which needles occur anywhere, plus the `!` count. Callers with
/// non-ASCII text pass the Unicode-lowercased text instead, matching the
/// previous `to_lowercase()` + `contains` behaviour exactly.
fn scan_needles<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> (Vec<bool>, usize) {
    let m = matcher();
    let mut found = vec![false; m.total];
    let mut state = 0usize;
    let mut bangs = 0usize;
    for part in parts {
        for &b in part {
            if b == b'!' {
                bangs += 1;
            }
            match byte_idx(b.to_ascii_lowercase()) {
                Some(c) => {
                    state = m.goto[state][c] as usize;
                    for &id in &m.out[state] {
                        found[id as usize] = true;
                    }
                }
                None => state = 0,
            }
        }
    }
    (found, bangs)
}

/// Canonical header name for a `Key:` line, or None. ASCII keys compare
/// case-insensitively without allocating; non-ASCII keys keep the exact
/// old Unicode-lowercase comparison.
fn header_kind(key: &str) -> Option<&'static str> {
    if key.is_ascii() {
        if key.eq_ignore_ascii_case("ticket") || key.eq_ignore_ascii_case("id") {
            Some("ticket")
        } else if key.eq_ignore_ascii_case("customer") || key.eq_ignore_ascii_case("from") {
            Some("customer")
        } else if key.eq_ignore_ascii_case("subject") {
            Some("subject")
        } else {
            None
        }
    } else {
        match key.to_lowercase().as_str() {
            "ticket" | "id" => Some("ticket"),
            "customer" | "from" => Some("customer"),
            "subject" => Some("subject"),
            _ => None,
        }
    }
}

/// `s.trim().to_string()` without the second allocation.
fn trim_in_place(s: &mut String) {
    let start = s.find(|c: char| !c.is_whitespace()).unwrap_or(s.len());
    let end = s.rfind(|c: char| !c.is_whitespace()).map_or(start, |i| {
        i + s[i..].chars().next().unwrap().len_utf8()
    });
    s.drain(..start);
    s.truncate(end - start);
}

/// Ticket file format: blocks separated by `---`, headers
/// `Ticket:`/`Customer:`/`Subject:`, blank line, body.
fn parse_tickets(input: &str) -> Vec<Ticket> {
    let mut tickets = Vec::new();
    for block in input.split("\n---") {
        let block = block.trim().trim_start_matches("---").trim();
        if block.is_empty() {
            continue;
        }
        let mut ticket = Ticket::default();
        let mut body: Vec<&str> = Vec::new();
        let mut in_body = false;
        for line in block.lines() {
            if !in_body {
                if line.trim().is_empty() {
                    in_body = true;
                    continue;
                }
                if let Some((key, value)) = line.split_once(':') {
                    match header_kind(key.trim()) {
                        Some("ticket") => { ticket.id = value.trim().to_string(); continue; }
                        Some("customer") => { ticket.customer = value.trim().to_string(); continue; }
                        Some("subject") => { ticket.subject = value.trim().to_string(); continue; }
                        _ => {}
                    }
                }
                in_body = true;
            }
            body.push(line);
        }
        let mut text = String::with_capacity(body.iter().map(|l| l.len() + 1).sum());
        for (i, line) in body.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            text.push_str(line);
        }
        trim_in_place(&mut text);
        ticket.body = text;
        if ticket.id.is_empty() {
            ticket.id = format!("T-{}", tickets.len() + 1);
        }
        if ticket.customer.is_empty() {
            ticket.customer = "customer".into();
        }
        if ticket.subject.is_empty() {
            ticket.subject = "(no subject)".into();
        }
        tickets.push(ticket);
    }
    tickets
}

fn classify_issue(found: &[bool]) -> Issue {
    let mut best = (Issue::Other, 0usize);
    let mut idx = 0;
    for (issue, needles) in ISSUE_RULES {
        let hits = found[idx..idx + needles.len()].iter().filter(|f| **f).count();
        idx += needles.len();
        if hits > best.1 {
            best = (*issue, hits);
        }
    }
    best.0
}

fn sentiment_score(found: &[bool], bangs: usize) -> i32 {
    let mut score = 0;
    for f in &found[..NEGATIVE.len()] {
        if *f {
            score -= 2;
        }
    }
    for f in &found[NEGATIVE.len()..NEGATIVE.len() + POSITIVE.len()] {
        if *f {
            score += 1;
        }
    }
    // Shouting / exclamation as a mild negative signal.
    if bangs >= 3 {
        score -= 1;
    }
    score
}

fn urgency(found: &[bool], sentiment: i32) -> (Urgency, Vec<(&'static str, i32)>) {
    let mut score = 0;
    let mut reasons = Vec::new();
    for (i, (_, points, reason)) in URGENCY_WEIGHTED.iter().enumerate() {
        if found[i] {
            score += points;
            reasons.push((*reason, *points));
        }
    }
    if sentiment <= -4 {
        score += 2;
        reasons.push(("strongly negative sentiment", 2));
    } else if sentiment < 0 {
        score += 1;
        reasons.push(("negative sentiment", 1));
    }
    let level = if score >= 6 {
        Urgency::Critical
    } else if score >= 4 {
        Urgency::High
    } else if score >= 2 {
        Urgency::Medium
    } else {
        Urgency::Low
    };
    (level, reasons)
}

/// Rank KB articles by keyword hits; return (article, hits) with hits > 0.
fn kb_lookup(found: &[bool]) -> Vec<(&'static KbArticle, usize)> {
    let mut scored: Vec<(&KbArticle, usize)> = Vec::new();
    let mut idx = 0;
    for a in KB {
        let hits = found[idx..idx + a.keywords.len()].iter().filter(|f| **f).count();
        idx += a.keywords.len();
        if hits > 0 {
            scored.push((a, hits));
        }
    }
    scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.id.cmp(b.0.id)));
    scored
}

#[derive(Debug)]
struct Resolution {
    issue: Issue,
    sentiment: Sentiment,
    sentiment_score: i32,
    urgency: Urgency,
    urgency_reasons: Vec<(&'static str, i32)>,
    kb: Vec<(&'static KbArticle, usize)>,
    escalate: bool,
    escalation_reason: &'static str,
    draft: String,
}

fn first_name(customer: &str) -> &str {
    let before = customer.split('<').next().unwrap_or(customer).trim();
    let first = before.split_whitespace().next().unwrap_or("there");
    first.split('@').next().unwrap_or(first)
}

fn resolve(ticket: &Ticket) -> Resolution {
    // One scan for every needle. ASCII text is folded on the fly while
    // scanning subject + " " + body; non-ASCII keeps the old behaviour of
    // Unicode-lowercasing the joined text first.
    let (found, bangs) = if ticket.subject.is_ascii() && ticket.body.is_ascii() {
        scan_needles([ticket.subject.as_bytes(), b" ", ticket.body.as_bytes()])
    } else {
        let lower = format!("{} {}", ticket.subject, ticket.body).to_lowercase();
        scan_needles([lower.as_bytes()])
    };
    let mut idx = 0;
    let issue = classify_issue(&found[idx..]);
    idx += ISSUE_RULES.iter().map(|(_, n)| n.len()).sum::<usize>();
    let s_score = sentiment_score(&found[idx..], bangs);
    idx += NEGATIVE.len() + POSITIVE.len();
    let (urg, urg_reasons) = urgency(&found[idx..], s_score);
    idx += URGENCY_WEIGHTED.len();
    let kb = kb_lookup(&found[idx..]);
    idx += KB.iter().map(|a| a.keywords.len()).sum::<usize>();
    let escalate_needle = found[idx..idx + ESCALATE_NEEDLES.len()].iter().any(|f| *f);
    let sentiment = if s_score <= -2 {
        Sentiment::Negative
    } else if s_score >= 2 {
        Sentiment::Positive
    } else {
        Sentiment::Neutral
    };
    let best_hits = kb.first().map(|(_, h)| *h).unwrap_or(0);

    // Escalate when: critical urgency, very unhappy customer, money/security
    // risk, or we have no confident KB answer for a non-trivial issue.
    let mut escalate = false;
    let mut reason = "";
    if urg == Urgency::Critical {
        escalate = true;
        reason = "critical urgency";
    } else if s_score <= -6 {
        escalate = true;
        reason = "very negative sentiment \u{2014} needs a human touch";
    } else if escalate_needle {
        escalate = true;
        reason = "billing/security risk needs human review";
    } else if best_hits == 0 && issue != Issue::FeatureRequest {
        escalate = true;
        reason = "no matching KB article \u{2014} low confidence";
    } else if urg == Urgency::High && sentiment == Sentiment::Negative {
        escalate = true;
        reason = "high urgency with negative sentiment";
    }
    if !escalate {
        reason = "KB answer available and urgency manageable";
    }

    let name = first_name(&ticket.customer);
    let apology = if sentiment == Sentiment::Negative {
        "I'm really sorry for the trouble — I understand how frustrating this is.\n\n"
    } else {
        "Thanks for getting in touch.\n\n"
    };
    let body = if let Some((article, _)) = kb.first() {
        format!("{} ({})\n\n{}", article.answer, article.id, "Please try that and let us know if it does not solve it.")
    } else {
        "I've passed this to a specialist who will follow up shortly. Could you share any extra details (screenshots, version, order number) that might help?".to_string()
    };
    let closing = if escalate {
        "\n\nI've also escalated this to our senior team so it gets priority attention."
    } else {
        ""
    };
    let draft = format!("Hi {name},\n\n{apology}{body}{closing}\n\nBest regards,\nSupport Team");

    Resolution {
        issue,
        sentiment,
        sentiment_score: s_score,
        urgency: urg,
        urgency_reasons: urg_reasons,
        kb,
        escalate,
        escalation_reason: reason,
        draft,
    }
}

fn print_report(tickets: &[Ticket]) {
    // Buffered: one lock + large buffer instead of a locked println! per line.
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(64 * 1024, stdout.lock());
    writeln!(out, "{} ticket(s)\n", tickets.len()).unwrap();
    let mut escalated = 0;
    // Most urgent first.
    let mut resolved: Vec<(&Ticket, Resolution)> =
        tickets.iter().map(|t| (t, resolve(t))).collect();
    resolved.sort_by(|a, b| b.1.urgency.cmp(&a.1.urgency));
    let mut seen_issues: BTreeSet<&str> = BTreeSet::new();

    for (ticket, r) in &resolved {
        seen_issues.insert(r.issue.label());
        if r.escalate {
            escalated += 1;
        }
        writeln!(
            out,
            "{} [{}] urgency={} sentiment={}({:+}) escalate={}",
            ticket.id,
            r.issue.label(),
            r.urgency.label(),
            r.sentiment.label(),
            r.sentiment_score,
            if r.escalate { "YES" } else { "no" }
        )
        .unwrap();
        writeln!(out, "   {} \u{2014} {}", ticket.customer, ticket.subject).unwrap();
        if !r.urgency_reasons.is_empty() {
            write!(out, "   Urgency signals: ").unwrap();
            for (i, (reason, points)) in r.urgency_reasons.iter().enumerate() {
                if i > 0 {
                    write!(out, "; ").unwrap();
                }
                write!(out, "{reason} (+{points})").unwrap();
            }
            writeln!(out).unwrap();
        }
        if r.kb.is_empty() {
            writeln!(out, "   KB: no match").unwrap();
        } else {
            write!(out, "   KB: ").unwrap();
            for (i, (a, h)) in r.kb.iter().take(3).enumerate() {
                if i > 0 {
                    write!(out, " | ").unwrap();
                }
                write!(out, "{} {} ({} keyword hits)", a.id, a.title, h).unwrap();
            }
            writeln!(out).unwrap();
        }
        writeln!(out, "   Escalation: {}", r.escalation_reason).unwrap();
        writeln!(out, "   Draft response (human review required):").unwrap();
        for line in r.draft.lines() {
            writeln!(out, "     {line}").unwrap();
        }
        writeln!(out).unwrap();
    }
    write!(out, "Summary: {escalated}/{} escalated; issue types seen: ", resolved.len()).unwrap();
    for (i, issue) in seen_issues.into_iter().enumerate() {
        if i > 0 {
            write!(out, ", ").unwrap();
        }
        write!(out, "{issue}").unwrap();
    }
    writeln!(out).unwrap();
}

const SAMPLE: &str = "\
Ticket: T-1001
Customer: Maya Patel
Subject: Locked out — password reset not working

I forgot my password and the reset email never arrives. I am locked out and cannot work. This is urgent, please help ASAP!
---
Ticket: T-1002
Customer: Jordan Kim
Subject: Charged twice for subscription

I was charged twice this month and I am furious. This is unacceptable and the worst billing experience. Refund me immediately!!!
---
Ticket: T-1003
Customer: Lee Chen
Subject: Dark mode feature request

Hi, thanks for the great app! A dark mode feature would be nice. Please add support when you can.
---
Ticket: T-1004
Customer: Ana Ruiz
Subject: Where is my package?

My delivery is late and tracking has not moved. When will my package arrive?
---
Ticket: T-1005
Customer: Tom Becker
Subject: Strange behaviour in reports

The reports page shows numbers in a colour I did not expect after the update. Not sure if this matters.
";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    println!("support-agent — ticket triage + KB draft (rules only, no LLM, sends nothing)\n");
    let input = if let Some(path) = args.first() {
        match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("could not read {path}: {e}");
                std::process::exit(2);
            }
        }
    } else {
        SAMPLE.to_string()
    };
    let tickets = parse_tickets(&input);
    if tickets.is_empty() {
        println!("No tickets parsed. Expected blocks separated by '---'.");
        return;
    }
    print_report(&tickets);
    if args.is_empty() {
        println!("\nTip: `cargo run -- tickets.txt` analyses your own file in the same format.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_issues_and_sentiment() {
        let tickets = parse_tickets(SAMPLE);
        assert_eq!(tickets.len(), 5);
        assert_eq!(resolve(&tickets[0]).issue, Issue::Login);
        assert_eq!(resolve(&tickets[1]).issue, Issue::Billing);
        assert_eq!(resolve(&tickets[2]).issue, Issue::FeatureRequest);
        assert_eq!(resolve(&tickets[2]).sentiment, Sentiment::Positive);
        assert_eq!(resolve(&tickets[1]).sentiment, Sentiment::Negative);
    }

    #[test]
    fn escalates_critical_and_no_kb_but_not_feature_request() {
        let tickets = parse_tickets(SAMPLE);
        let locked = resolve(&tickets[0]);
        assert!(locked.urgency >= Urgency::High);
        assert!(locked.escalate);
        assert_eq!(locked.kb[0].0.id, "KB-101");

        let feature = resolve(&tickets[2]);
        assert!(!feature.escalate);
        assert_eq!(feature.kb[0].0.id, "KB-106");

        let unknown = resolve(&tickets[4]);
        assert!(unknown.kb.is_empty());
        assert!(unknown.escalate, "no KB match should escalate");
    }

    #[test]
    fn draft_is_personalised_and_apologetic_when_negative() {
        let tickets = parse_tickets(SAMPLE);
        let r = resolve(&tickets[1]);
        assert!(r.draft.contains("Hi Jordan"));
        assert!(r.draft.contains("sorry"));
        assert!(r.draft.contains("KB-102"));
    }
}
