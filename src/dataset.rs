//! Deterministic enterprise tool catalog + labeled agent-query eval set.

use crate::schema::{Tool, ToolParam};

#[derive(Clone, Copy, Debug)]
pub struct LabeledQuery {
    pub text: &'static str,
    /// Qualified names (`stripe.create_refund`) that are relevant.
    pub relevant: &'static [&'static str],
    pub kind: QueryKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryKind {
    Keyword,
    Paraphrase,
    Typo,
    Abbrev,
    Disambiguate,
}

struct Spec {
    ns: &'static str,
    name: &'static str,
    desc: &'static str,
    tags: &'static [&'static str],
    params: &'static [(&'static str, &'static str, &'static str, bool)],
}

fn param(name: &str, ty: &str, desc: &str, required: bool) -> ToolParam {
    ToolParam {
        name: name.into(),
        ty: ty.into(),
        description: desc.into(),
        required,
    }
}

fn materialize(id: u32, s: &Spec) -> Tool {
    let mut t = Tool {
        id,
        namespace: s.ns.into(),
        name: s.name.into(),
        description: s.desc.into(),
        params: s
            .params
            .iter()
            .map(|(n, ty, d, r)| param(n, ty, d, *r))
            .collect(),
        tags: s.tags.iter().map(|x| (*x).to_string()).collect(),
        schema_tokens: 0,
        key: String::new(),
    };
    t.finalize_tokens();
    t.key = t.qualified_name();
    t
}

const CANON: &[Spec] = &[
    // --- Stripe / payments ---
    Spec {
        ns: "stripe",
        name: "create_refund",
        desc: "Refund a card charge or payment intent. Return funds to the customer for a duplicate, fraudulent, or disputed charge. Partial refunds supported.",
        tags: &["payments", "refund", "card", "charge"],
        params: &[
            ("charge_id", "string", "Charge or payment intent to reverse", true),
            ("amount", "integer", "Amount in cents; omit for full refund", false),
            ("reason", "string", "duplicate, fraudulent, or requested_by_customer", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "create_payment_intent",
        desc: "Create a PaymentIntent to collect a card payment. Authorize and optionally capture funds from a customer payment method.",
        tags: &["payments", "charge", "intent", "card"],
        params: &[
            ("amount", "integer", "Amount in the smallest currency unit", true),
            ("currency", "string", "ISO currency code", true),
            ("customer", "string", "Stripe customer id", false),
            ("capture_method", "string", "automatic or manual authorization", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "capture_payment",
        desc: "Capture a previously authorized PaymentIntent. Confirm an uncaptured card authorization and collect the funds.",
        tags: &["payments", "capture", "auth"],
        params: &[
            ("payment_intent_id", "string", "Authorized intent to capture", true),
            ("amount_to_capture", "integer", "Partial capture amount", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "list_charges",
        desc: "List card charges and payment history for a customer or across the account.",
        tags: &["payments", "charges", "history"],
        params: &[
            ("customer", "string", "Filter by customer", false),
            ("limit", "integer", "Page size", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "create_customer",
        desc: "Create a Stripe customer record with email, name, and default payment method.",
        tags: &["payments", "customer", "crm"],
        params: &[
            ("email", "string", "Customer email", true),
            ("name", "string", "Display name", false),
            ("payment_method", "string", "Default card", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "create_invoice",
        desc: "Create a draft invoice for a customer, adding line items for a billing cycle.",
        tags: &["payments", "invoice", "billing"],
        params: &[
            ("customer", "string", "Customer to bill", true),
            ("collection_method", "string", "charge_automatically or send_invoice", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "void_invoice",
        desc: "Void an open invoice so it can no longer be paid. Cancels a draft or open invoice.",
        tags: &["payments", "invoice"],
        params: &[("invoice_id", "string", "Invoice to void", true)],
    },
    Spec {
        ns: "stripe",
        name: "create_subscription",
        desc: "Start a recurring subscription for a customer on a price or product plan.",
        tags: &["payments", "subscription", "billing"],
        params: &[
            ("customer", "string", "Subscriber", true),
            ("price_id", "string", "Recurring price", true),
        ],
    },
    Spec {
        ns: "stripe",
        name: "cancel_subscription",
        desc: "Cancel a live subscription immediately or at period end. Stop recurring billing.",
        tags: &["payments", "subscription"],
        params: &[
            ("subscription_id", "string", "Subscription to cancel", true),
            ("at_period_end", "boolean", "Delay cancellation until period end", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "create_payout",
        desc: "Send a payout of available balance to the connected bank account.",
        tags: &["payments", "payout", "bank"],
        params: &[
            ("amount", "integer", "Payout amount in cents", true),
            ("currency", "string", "Currency", true),
        ],
    },
    Spec {
        ns: "ramp",
        name: "block_vendor_payout",
        desc: "Freeze, hold, or block a suspicious or shady vendor payout before funds leave the account. Stop a fraudulent accounts-payable payout to a flagged vendor.",
        tags: &["payout", "vendor", "freeze", "block", "fraud", "hold"],
        params: &[
            ("vendor_id", "string", "Vendor whose payout to hold", true),
            ("payout_id", "string", "Payout to freeze or block", true),
            ("reason", "string", "suspicious, shady, or fraud review", false),
        ],
    },
    Spec {
        ns: "stripe",
        name: "list_disputes",
        desc: "List chargebacks and disputes on card payments, including evidence status.",
        tags: &["payments", "dispute", "chargeback"],
        params: &[("charge", "string", "Filter by charge", false)],
    },
    Spec {
        ns: "stripe",
        name: "update_payment_method",
        desc: "Update a saved card or bank payment method: billing details, expiry, default.",
        tags: &["payments", "card", "method"],
        params: &[
            ("payment_method_id", "string", "Method to update", true),
            ("exp_month", "integer", "New expiry month", false),
        ],
    },
    // --- Ramp / expenses ---
    Spec {
        ns: "ramp",
        name: "submit_expense",
        desc: "Submit an employee expense report with merchant, amount, and receipt for reimbursement.",
        tags: &["expenses", "reimburse", "receipt"],
        params: &[
            ("amount", "number", "Spend amount", true),
            ("merchant", "string", "Vendor or merchant name", true),
            ("receipt_id", "string", "Attached receipt", false),
            ("category", "string", "GL category", false),
        ],
    },
    Spec {
        ns: "ramp",
        name: "approve_expense",
        desc: "Approve a pending expense report so accounting can reimburse the employee.",
        tags: &["expenses", "approval", "workflow"],
        params: &[
            ("expense_id", "string", "Expense to approve", true),
            ("approver", "string", "Manager identity", false),
        ],
    },
    Spec {
        ns: "ramp",
        name: "list_transactions",
        desc: "List Ramp card transactions and spend events, filterable by card, vendor, or date.",
        tags: &["expenses", "transactions", "card"],
        params: &[
            ("card_id", "string", "Virtual or physical card", false),
            ("vendor", "string", "Merchant filter", false),
        ],
    },
    Spec {
        ns: "ramp",
        name: "create_vendor",
        desc: "Create an accounts-payable vendor with bank details for bill pay.",
        tags: &["vendors", "billpay", "ap"],
        params: &[
            ("name", "string", "Vendor legal name", true),
            ("routing_number", "string", "ACH routing", false),
            ("account_number", "string", "Bank account", false),
        ],
    },
    Spec {
        ns: "ramp",
        name: "issue_virtual_card",
        desc: "Issue a virtual spend card with a merchant lock, limit, and expiration for a vendor.",
        tags: &["cards", "virtual", "spend"],
        params: &[
            ("limit", "number", "Spend limit", true),
            ("merchant_lock", "string", "Restrict to a vendor", false),
            ("owner", "string", "Cardholder", true),
        ],
    },
    Spec {
        ns: "ramp",
        name: "freeze_card",
        desc: "Freeze or suspend a Ramp card immediately to stop further authorizations.",
        tags: &["cards", "fraud", "freeze"],
        params: &[("card_id", "string", "Card to freeze", true)],
    },
    Spec {
        ns: "ramp",
        name: "sync_receipt",
        desc: "Attach or OCR-sync a receipt image to a Ramp transaction for close-the-books matching.",
        tags: &["receipts", "ocr", "expenses"],
        params: &[
            ("transaction_id", "string", "Card transaction", true),
            ("image_url", "string", "Receipt image", true),
        ],
    },
    Spec {
        ns: "ramp",
        name: "get_spend_policy",
        desc: "Fetch spend policy rules: category limits, merchant restrictions, and approval thresholds.",
        tags: &["policy", "spend", "compliance"],
        params: &[("policy_id", "string", "Policy identifier", false)],
    },
    Spec {
        ns: "ramp",
        name: "list_bills",
        desc: "List accounts-payable bills awaiting payment, with due date and vendor.",
        tags: &["billpay", "ap", "vendors"],
        params: &[("status", "string", "open, scheduled, paid", false)],
    },
    Spec {
        ns: "ramp",
        name: "reimburse_employee",
        desc: "Pay out an approved out-of-pocket reimbursement to an employee's bank account.",
        tags: &["reimburse", "payroll", "expenses"],
        params: &[
            ("expense_id", "string", "Approved expense", true),
            ("amount", "number", "Reimbursement amount", true),
        ],
    },
    // --- GitHub ---
    Spec {
        ns: "github",
        name: "create_pull_request",
        desc: "Open a pull request from a head branch into a base branch. Create a PR with title and body.",
        tags: &["vcs", "pr", "review"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("title", "string", "PR title", true),
            ("head", "string", "Source branch", true),
            ("base", "string", "Target branch", true),
            ("body", "string", "Description", false),
        ],
    },
    Spec {
        ns: "github",
        name: "request_reviewers",
        desc: "Request reviewers on an open pull request. Assign GitHub users or teams to review the PR.",
        tags: &["vcs", "pr", "review"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("pull_number", "integer", "PR number", true),
            ("reviewers", "array", "User logins", true),
        ],
    },
    Spec {
        ns: "github",
        name: "merge_pull_request",
        desc: "Merge an approved pull request using merge, squash, or rebase.",
        tags: &["vcs", "pr", "merge"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("pull_number", "integer", "PR number", true),
            ("merge_method", "string", "merge, squash, rebase", false),
        ],
    },
    Spec {
        ns: "github",
        name: "list_pull_request_reviews",
        desc: "List reviews and approval state on a pull request.",
        tags: &["vcs", "pr", "review"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("pull_number", "integer", "PR number", true),
        ],
    },
    Spec {
        ns: "github",
        name: "create_issue",
        desc: "Create a GitHub issue with title, body, labels, and assignees.",
        tags: &["vcs", "issues"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("title", "string", "Issue title", true),
            ("body", "string", "Markdown body", false),
            ("labels", "array", "Label names", false),
        ],
    },
    Spec {
        ns: "github",
        name: "add_comment",
        desc: "Add a comment on a GitHub issue or pull request discussion.",
        tags: &["vcs", "comment"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("issue_number", "integer", "Issue or PR number", true),
            ("body", "string", "Comment markdown", true),
        ],
    },
    Spec {
        ns: "github",
        name: "list_commits",
        desc: "List commits on a repository branch with SHA, author, and message.",
        tags: &["vcs", "commits"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("sha", "string", "Branch or commit SHA", false),
        ],
    },
    Spec {
        ns: "github",
        name: "create_release",
        desc: "Publish a GitHub release from a git tag with changelog notes.",
        tags: &["vcs", "release"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("tag_name", "string", "Git tag", true),
            ("body", "string", "Release notes", false),
        ],
    },
    Spec {
        ns: "github",
        name: "search_code",
        desc: "Search repository code with GitHub code search syntax.",
        tags: &["vcs", "search"],
        params: &[
            ("q", "string", "Search query", true),
            ("repo", "string", "Optional repo qualifier", false),
        ],
    },
    Spec {
        ns: "github",
        name: "get_file_contents",
        desc: "Read a file from a repository at a given ref. Fetch file contents from GitHub.",
        tags: &["vcs", "files"],
        params: &[
            ("repo", "string", "owner/name", true),
            ("path", "string", "File path", true),
            ("ref", "string", "Branch or SHA", false),
        ],
    },
    // --- Slack ---
    Spec {
        ns: "slack",
        name: "post_message",
        desc: "Post a message to a Slack channel or thread. Send chat text with optional blocks.",
        tags: &["chat", "message", "notify"],
        params: &[
            ("channel", "string", "Channel id or name", true),
            ("text", "string", "Message text", true),
            ("thread_ts", "string", "Thread parent", false),
        ],
    },
    Spec {
        ns: "slack",
        name: "search_messages",
        desc: "Search Slack message history with keywords, from-user, and in-channel filters.",
        tags: &["chat", "search"],
        params: &[("query", "string", "Slack search query", true)],
    },
    Spec {
        ns: "slack",
        name: "list_channels",
        desc: "List Slack conversations and public channels the bot can access.",
        tags: &["chat", "channels"],
        params: &[("limit", "integer", "Page size", false)],
    },
    Spec {
        ns: "slack",
        name: "upload_file",
        desc: "Upload a file or snippet to a Slack channel.",
        tags: &["chat", "files"],
        params: &[
            ("channel", "string", "Destination channel", true),
            ("filename", "string", "File name", true),
            ("content", "string", "File bytes or text", true),
        ],
    },
    Spec {
        ns: "slack",
        name: "create_channel",
        desc: "Create a public or private Slack channel.",
        tags: &["chat", "channels"],
        params: &[
            ("name", "string", "Channel name", true),
            ("is_private", "boolean", "Private channel", false),
        ],
    },
    Spec {
        ns: "slack",
        name: "add_reaction",
        desc: "Add an emoji reaction to a Slack message.",
        tags: &["chat", "emoji"],
        params: &[
            ("channel", "string", "Channel", true),
            ("timestamp", "string", "Message ts", true),
            ("name", "string", "Emoji name", true),
        ],
    },
    Spec {
        ns: "slack",
        name: "invite_user",
        desc: "Invite a user to a Slack channel.",
        tags: &["chat", "users"],
        params: &[
            ("channel", "string", "Channel", true),
            ("user", "string", "User id", true),
        ],
    },
    // --- Linear ---
    Spec {
        ns: "linear",
        name: "create_issue",
        desc: "Create a Linear issue in a team with title, description, priority, and labels.",
        tags: &["tickets", "issues", "pm"],
        params: &[
            ("team_id", "string", "Linear team", true),
            ("title", "string", "Issue title", true),
            ("description", "string", "Markdown", false),
            ("priority", "integer", "0-4 priority", false),
        ],
    },
    Spec {
        ns: "linear",
        name: "update_issue_status",
        desc: "Move a Linear issue to a workflow state such as In Progress or Done.",
        tags: &["tickets", "workflow"],
        params: &[
            ("issue_id", "string", "Issue id", true),
            ("state", "string", "Workflow state name", true),
        ],
    },
    Spec {
        ns: "linear",
        name: "list_issues",
        desc: "List Linear issues filtered by team, assignee, state, or cycle.",
        tags: &["tickets", "search"],
        params: &[
            ("team_id", "string", "Team", false),
            ("assignee", "string", "User", false),
        ],
    },
    Spec {
        ns: "linear",
        name: "add_comment",
        desc: "Comment on a Linear issue.",
        tags: &["tickets", "comment"],
        params: &[
            ("issue_id", "string", "Issue", true),
            ("body", "string", "Markdown comment", true),
        ],
    },
    Spec {
        ns: "linear",
        name: "assign_issue",
        desc: "Assign a Linear issue to a user.",
        tags: &["tickets", "assign"],
        params: &[
            ("issue_id", "string", "Issue", true),
            ("assignee_id", "string", "User id", true),
        ],
    },
    Spec {
        ns: "linear",
        name: "create_project",
        desc: "Create a Linear project with a target date and team.",
        tags: &["tickets", "projects"],
        params: &[
            ("name", "string", "Project name", true),
            ("team_id", "string", "Team", true),
        ],
    },
    // --- Jira ---
    Spec {
        ns: "jira",
        name: "create_issue",
        desc: "Create a Jira issue (bug, story, task) in a project with summary and description.",
        tags: &["tickets", "jira", "issues"],
        params: &[
            ("project", "string", "Project key", true),
            ("summary", "string", "Issue summary", true),
            ("issuetype", "string", "Bug, Story, Task", true),
            ("description", "string", "ADF or markdown", false),
        ],
    },
    Spec {
        ns: "jira",
        name: "transition_issue",
        desc: "Transition a Jira issue to another workflow status (In Progress, Done).",
        tags: &["tickets", "jira", "workflow"],
        params: &[
            ("issue_key", "string", "e.g. ENG-123", true),
            ("transition_id", "string", "Workflow transition", true),
        ],
    },
    Spec {
        ns: "jira",
        name: "search_jql",
        desc: "Search Jira issues with JQL. Find tickets matching a Jira Query Language expression.",
        tags: &["tickets", "jira", "search"],
        params: &[("jql", "string", "JQL string", true)],
    },
    Spec {
        ns: "jira",
        name: "add_comment",
        desc: "Add a comment to a Jira issue.",
        tags: &["tickets", "jira", "comment"],
        params: &[
            ("issue_key", "string", "Issue key", true),
            ("body", "string", "Comment body", true),
        ],
    },
    Spec {
        ns: "jira",
        name: "assign_issue",
        desc: "Assign a Jira issue to an account id.",
        tags: &["tickets", "jira", "assign"],
        params: &[
            ("issue_key", "string", "Issue key", true),
            ("account_id", "string", "Assignee", true),
        ],
    },
    // --- Postgres ---
    Spec {
        ns: "postgres",
        name: "execute_sql",
        desc: "Execute a parameterized SQL statement against Postgres and return rows.",
        tags: &["db", "sql", "query"],
        params: &[
            ("sql", "string", "SQL text", true),
            ("params", "array", "Bind parameters", false),
        ],
    },
    Spec {
        ns: "postgres",
        name: "explain_query",
        desc: "Run EXPLAIN ANALYZE on a SQL query and return the planner plan for tuning.",
        tags: &["db", "sql", "perf"],
        params: &[("sql", "string", "SQL to explain", true)],
    },
    Spec {
        ns: "postgres",
        name: "list_tables",
        desc: "List tables and views in a Postgres schema with estimated row counts.",
        tags: &["db", "schema"],
        params: &[("schema", "string", "Schema name, default public", false)],
    },
    Spec {
        ns: "postgres",
        name: "create_index",
        desc: "Create a btree or gin index on a Postgres table column to speed up lookups.",
        tags: &["db", "index", "ddl"],
        params: &[
            ("table", "string", "Table name", true),
            ("columns", "array", "Indexed columns", true),
            ("using", "string", "btree, gin, gist", false),
        ],
    },
    Spec {
        ns: "postgres",
        name: "vacuum_analyze",
        desc: "VACUUM ANALYZE a table to reclaim storage and refresh planner statistics.",
        tags: &["db", "maintenance"],
        params: &[("table", "string", "Target table", true)],
    },
    // --- AWS ---
    Spec {
        ns: "aws",
        name: "s3_put_object",
        desc: "Upload an object to an S3 bucket at a key. Put file bytes into S3.",
        tags: &["aws", "s3", "storage"],
        params: &[
            ("bucket", "string", "Bucket name", true),
            ("key", "string", "Object key", true),
            ("body", "string", "Object bytes", true),
        ],
    },
    Spec {
        ns: "aws",
        name: "s3_get_object",
        desc: "Download an object from S3 by bucket and key.",
        tags: &["aws", "s3", "storage"],
        params: &[
            ("bucket", "string", "Bucket name", true),
            ("key", "string", "Object key", true),
        ],
    },
    Spec {
        ns: "aws",
        name: "ec2_run_instances",
        desc: "Launch EC2 instances from an AMI with instance type and subnet.",
        tags: &["aws", "ec2", "compute"],
        params: &[
            ("image_id", "string", "AMI", true),
            ("instance_type", "string", "e.g. m6i.large", true),
            ("count", "integer", "Number of instances", false),
        ],
    },
    Spec {
        ns: "aws",
        name: "iam_create_role",
        desc: "Create an IAM role with a trust policy and optional managed policy attachments.",
        tags: &["aws", "iam", "security"],
        params: &[
            ("role_name", "string", "Role name", true),
            ("assume_role_policy", "string", "Trust policy JSON", true),
        ],
    },
    Spec {
        ns: "aws",
        name: "cloudwatch_get_metrics",
        desc: "Query CloudWatch metrics for a namespace, metric name, and dimensions.",
        tags: &["aws", "metrics", "observability"],
        params: &[
            ("namespace", "string", "e.g. AWS/EC2", true),
            ("metric_name", "string", "Metric", true),
        ],
    },
    Spec {
        ns: "aws",
        name: "lambda_invoke",
        desc: "Invoke an AWS Lambda function with a JSON payload, sync or async.",
        tags: &["aws", "lambda", "compute"],
        params: &[
            ("function_name", "string", "Lambda name or ARN", true),
            ("payload", "object", "JSON payload", true),
        ],
    },
    Spec {
        ns: "aws",
        name: "rds_create_snapshot",
        desc: "Create a snapshot of an RDS database instance for backup.",
        tags: &["aws", "rds", "backup"],
        params: &[
            ("db_instance_id", "string", "RDS instance", true),
            ("snapshot_id", "string", "Snapshot identifier", true),
        ],
    },
    // --- Kubernetes ---
    Spec {
        ns: "k8s",
        name: "apply_manifest",
        desc: "Apply a Kubernetes YAML manifest (kubectl apply) to create or patch resources.",
        tags: &["k8s", "deploy", "yaml"],
        params: &[
            ("manifest", "string", "YAML document", true),
            ("namespace", "string", "Target namespace", false),
        ],
    },
    Spec {
        ns: "k8s",
        name: "get_pods",
        desc: "List pods in a namespace with status, node, and restart counts.",
        tags: &["k8s", "pods"],
        params: &[
            ("namespace", "string", "Namespace", false),
            ("label_selector", "string", "k8s label selector", false),
        ],
    },
    Spec {
        ns: "k8s",
        name: "rollout_restart",
        desc: "Trigger a rolling restart of a Kubernetes deployment so pods pick up a new spec or recover from CrashLoopBackOff. Restart crashlooping pods.",
        tags: &["k8s", "deploy", "rollout", "crashloop", "pods"],
        params: &[
            ("deployment", "string", "Deployment name", true),
            ("namespace", "string", "Namespace", false),
        ],
    },
    Spec {
        ns: "k8s",
        name: "scale_deployment",
        desc: "Scale a Kubernetes deployment to a desired replica count.",
        tags: &["k8s", "deploy", "scale"],
        params: &[
            ("deployment", "string", "Deployment name", true),
            ("replicas", "integer", "Desired replicas", true),
            ("namespace", "string", "Namespace", false),
        ],
    },
    Spec {
        ns: "k8s",
        name: "get_logs",
        desc: "Fetch logs from a Kubernetes pod or deployment container.",
        tags: &["k8s", "logs", "debug"],
        params: &[
            ("pod", "string", "Pod name", true),
            ("namespace", "string", "Namespace", false),
            ("tail_lines", "integer", "Last N lines", false),
        ],
    },
    // --- Gmail ---
    Spec {
        ns: "gmail",
        name: "send_email",
        desc: "Send an email via Gmail to recipients with subject and body.",
        tags: &["email", "gmail", "notify"],
        params: &[
            ("to", "array", "Recipient addresses", true),
            ("subject", "string", "Subject", true),
            ("body", "string", "Plain or HTML body", true),
        ],
    },
    Spec {
        ns: "gmail",
        name: "search_messages",
        desc: "Search Gmail with Gmail query syntax (from, subject, has:attachment).",
        tags: &["email", "gmail", "search"],
        params: &[("q", "string", "Gmail search query", true)],
    },
    Spec {
        ns: "gmail",
        name: "create_draft",
        desc: "Create a Gmail draft without sending.",
        tags: &["email", "gmail", "draft"],
        params: &[
            ("to", "array", "Recipients", true),
            ("subject", "string", "Subject", true),
            ("body", "string", "Body", true),
        ],
    },
    Spec {
        ns: "gmail",
        name: "list_threads",
        desc: "List Gmail threads in the inbox or a label.",
        tags: &["email", "gmail"],
        params: &[("label", "string", "Label id", false)],
    },
    // --- Calendar ---
    Spec {
        ns: "calendar",
        name: "create_event",
        desc: "Create a calendar event with attendees, start, and end times.",
        tags: &["calendar", "meetings"],
        params: &[
            ("title", "string", "Event title", true),
            ("start", "string", "ISO start", true),
            ("end", "string", "ISO end", true),
            ("attendees", "array", "Email list", false),
        ],
    },
    Spec {
        ns: "calendar",
        name: "list_events",
        desc: "List calendar events in a time window.",
        tags: &["calendar", "meetings"],
        params: &[
            ("time_min", "string", "Window start", true),
            ("time_max", "string", "Window end", true),
        ],
    },
    Spec {
        ns: "calendar",
        name: "update_event",
        desc: "Update an existing calendar event time, title, or attendee list.",
        tags: &["calendar", "meetings"],
        params: &[
            ("event_id", "string", "Event id", true),
            ("start", "string", "New start", false),
        ],
    },
    Spec {
        ns: "calendar",
        name: "find_availability",
        desc: "Find free/busy availability across attendees and propose meeting slots.",
        tags: &["calendar", "scheduling"],
        params: &[
            ("attendees", "array", "Emails", true),
            ("duration_minutes", "integer", "Meeting length", true),
        ],
    },
    // --- Salesforce ---
    Spec {
        ns: "salesforce",
        name: "create_lead",
        desc: "Create a Salesforce CRM lead with company, email, and status.",
        tags: &["crm", "salesforce", "leads"],
        params: &[
            ("last_name", "string", "Last name", true),
            ("company", "string", "Company", true),
            ("email", "string", "Email", false),
        ],
    },
    Spec {
        ns: "salesforce",
        name: "update_opportunity",
        desc: "Update a Salesforce opportunity stage, amount, or close date in the pipeline.",
        tags: &["crm", "salesforce", "deals"],
        params: &[
            ("opportunity_id", "string", "Opportunity id", true),
            ("stage", "string", "Pipeline stage", false),
            ("amount", "number", "Deal amount", false),
        ],
    },
    Spec {
        ns: "salesforce",
        name: "search_accounts",
        desc: "Search Salesforce accounts by name, domain, or owner.",
        tags: &["crm", "salesforce", "accounts"],
        params: &[("q", "string", "Account search", true)],
    },
    Spec {
        ns: "salesforce",
        name: "create_contact",
        desc: "Create a Salesforce contact linked to an account.",
        tags: &["crm", "salesforce", "contacts"],
        params: &[
            ("last_name", "string", "Last name", true),
            ("account_id", "string", "Parent account", false),
            ("email", "string", "Email", false),
        ],
    },
    Spec {
        ns: "salesforce",
        name: "log_activity",
        desc: "Log a call or email activity against a Salesforce lead, contact, or opportunity.",
        tags: &["crm", "salesforce", "activity"],
        params: &[
            ("who_id", "string", "Lead or contact", true),
            ("subject", "string", "Activity subject", true),
            ("type", "string", "Call or Email", true),
        ],
    },
    // --- Datadog ---
    Spec {
        ns: "datadog",
        name: "query_metrics",
        desc: "Query Datadog timeseries metrics with a metric query over a time range.",
        tags: &["observability", "metrics", "datadog"],
        params: &[
            ("query", "string", "Datadog metric query", true),
            ("from", "integer", "Unix start", true),
            ("to", "integer", "Unix end", true),
        ],
    },
    Spec {
        ns: "datadog",
        name: "create_monitor",
        desc: "Create a Datadog monitor alert on a metric, log, or APM query with thresholds.",
        tags: &["observability", "alerts", "datadog"],
        params: &[
            ("name", "string", "Monitor name", true),
            ("query", "string", "Monitor query", true),
            ("message", "string", "Alert message / @pagerduty", false),
        ],
    },
    Spec {
        ns: "datadog",
        name: "search_logs",
        desc: "Search Datadog logs with a query string and time range.",
        tags: &["observability", "logs", "datadog"],
        params: &[
            ("query", "string", "Log query", true),
            ("from", "string", "Start", true),
            ("to", "string", "End", true),
        ],
    },
    Spec {
        ns: "datadog",
        name: "list_monitors",
        desc: "List Datadog monitors and their current alert status.",
        tags: &["observability", "alerts", "datadog"],
        params: &[("name", "string", "Name filter", false)],
    },
    // --- Sentry ---
    Spec {
        ns: "sentry",
        name: "list_issues",
        desc: "List unresolved Sentry error issues for a project, sorted by event count.",
        tags: &["observability", "errors", "sentry"],
        params: &[
            ("project", "string", "Sentry project slug", true),
            ("query", "string", "Issue search", false),
        ],
    },
    Spec {
        ns: "sentry",
        name: "resolve_issue",
        desc: "Resolve or archive a Sentry issue so it drops out of the unresolved inbox.",
        tags: &["observability", "errors", "sentry"],
        params: &[("issue_id", "string", "Issue id", true)],
    },
    Spec {
        ns: "sentry",
        name: "query_events",
        desc: "Query Sentry error events and stack traces for an issue.",
        tags: &["observability", "errors", "sentry"],
        params: &[
            ("issue_id", "string", "Issue id", true),
            ("limit", "integer", "Event page size", false),
        ],
    },
    Spec {
        ns: "sentry",
        name: "create_release",
        desc: "Register a Sentry release with commits so regressions can be attributed.",
        tags: &["observability", "release", "sentry"],
        params: &[
            ("version", "string", "Release version", true),
            ("project", "string", "Project slug", true),
        ],
    },
];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0
    }
    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[(self.next() as usize) % xs.len()]
    }
}

const FILL_NS: &[&str] = &[
    "stripe",
    "ramp",
    "github",
    "slack",
    "linear",
    "jira",
    "postgres",
    "aws",
    "k8s",
    "gmail",
    "calendar",
    "salesforce",
    "datadog",
    "sentry",
    "okta",
    "pagerduty",
    "notion",
    "figma",
    "twilio",
    "plaid",
    "netsuite",
    "workday",
    "snowflake",
    "redis",
];
const FILL_VERB: &[&str] = &[
    "list",
    "get",
    "create",
    "update",
    "delete",
    "search",
    "archive",
    "export",
    "import",
    "sync",
    "validate",
    "preview",
    "clone",
    "move",
    "count",
    "bulk_update",
];
const FILL_OBJ: &[&str] = &[
    "record",
    "item",
    "widget",
    "setting",
    "webhook",
    "token",
    "folder",
    "label",
    "group",
    "member",
    "attachment",
    "template",
    "rule",
    "filter",
    "dashboard",
    "report",
    "snapshot",
    "config",
    "secret",
    "feature_flag",
    "environment",
    "workspace",
    "comment_thread",
    "audit_log",
    "quota",
    "usage_record",
];

fn filler_tool(id: u32, rng: &mut Lcg) -> Tool {
    let ns = *rng.pick(FILL_NS);
    let verb = *rng.pick(FILL_VERB);
    let obj = *rng.pick(FILL_OBJ);
    let n = (rng.next() % 97) as u32;
    let uniq = rng.next();
    let name = format!("{verb}_{obj}_{n}_{:08x}", uniq as u32);
    let desc = format!(
        "Generic {ns} helper to {verb} a {obj} resource (synthetic catalog filler #{n}, token {:08x}). \
         Not a primary payments, ticketing, or deploy path.",
        uniq as u32
    );
    let mut t = Tool {
        id,
        namespace: ns.into(),
        name,
        description: desc,
        params: vec![
            param("id", "string", "Resource id", true),
            param("dry_run", "boolean", "Preview only", false),
        ],
        tags: vec!["synthetic".into(), obj.into(), verb.into()],
        schema_tokens: 0,
        key: String::new(),
    };
    t.finalize_tokens();
    t.key = t.qualified_name();
    t
}

/// Deterministic catalog of `n` tools. Canonical MCP tools occupy ids `0..CANON.len()`.
pub fn generate_catalog(n: usize) -> Vec<Tool> {
    let n = n.max(CANON.len());
    let mut tools = Vec::with_capacity(n);
    for (i, spec) in CANON.iter().enumerate() {
        tools.push(materialize(i as u32, spec));
    }
    let mut rng = Lcg(0xC0FF_EE42_D00D_A5A5);
    let mut i = tools.len() as u32;
    while tools.len() < n {
        tools.push(filler_tool(i, &mut rng));
        i += 1;
    }
    tools
}

pub fn canonical_count() -> usize {
    CANON.len()
}

pub fn labeled_queries() -> Vec<LabeledQuery> {
    vec![
        // Keyword / near-exact
        q(
            "stripe create refund",
            &["stripe.create_refund"],
            QueryKind::Keyword,
        ),
        q(
            "create a payment intent",
            &["stripe.create_payment_intent"],
            QueryKind::Keyword,
        ),
        q(
            "capture authorized payment",
            &["stripe.capture_payment"],
            QueryKind::Keyword,
        ),
        q(
            "list stripe charges",
            &["stripe.list_charges"],
            QueryKind::Keyword,
        ),
        q(
            "create stripe customer",
            &["stripe.create_customer"],
            QueryKind::Keyword,
        ),
        q(
            "create an invoice",
            &["stripe.create_invoice"],
            QueryKind::Keyword,
        ),
        q(
            "void an invoice",
            &["stripe.void_invoice"],
            QueryKind::Keyword,
        ),
        q(
            "start a subscription",
            &["stripe.create_subscription"],
            QueryKind::Keyword,
        ),
        q(
            "cancel subscription",
            &["stripe.cancel_subscription"],
            QueryKind::Keyword,
        ),
        q(
            "create payout to bank",
            &["stripe.create_payout"],
            QueryKind::Keyword,
        ),
        q(
            "list card disputes",
            &["stripe.list_disputes"],
            QueryKind::Keyword,
        ),
        q(
            "update payment method expiry",
            &["stripe.update_payment_method"],
            QueryKind::Keyword,
        ),
        q(
            "submit an expense report",
            &["ramp.submit_expense"],
            QueryKind::Keyword,
        ),
        q(
            "approve pending expense",
            &["ramp.approve_expense"],
            QueryKind::Keyword,
        ),
        q(
            "list ramp card transactions",
            &["ramp.list_transactions"],
            QueryKind::Keyword,
        ),
        q(
            "create a vendor for bill pay",
            &["ramp.create_vendor"],
            QueryKind::Keyword,
        ),
        q(
            "issue a virtual card",
            &["ramp.issue_virtual_card"],
            QueryKind::Keyword,
        ),
        q(
            "freeze the corporate card",
            &["ramp.freeze_card"],
            QueryKind::Keyword,
        ),
        q(
            "attach receipt to transaction",
            &["ramp.sync_receipt"],
            QueryKind::Keyword,
        ),
        q(
            "get spend policy limits",
            &["ramp.get_spend_policy"],
            QueryKind::Keyword,
        ),
        q(
            "list unpaid bills",
            &["ramp.list_bills"],
            QueryKind::Keyword,
        ),
        q(
            "reimburse an employee",
            &["ramp.reimburse_employee"],
            QueryKind::Keyword,
        ),
        q(
            "create github pull request",
            &["github.create_pull_request"],
            QueryKind::Keyword,
        ),
        q(
            "request reviewers on the pr",
            &["github.request_reviewers"],
            QueryKind::Keyword,
        ),
        q(
            "merge the pull request",
            &["github.merge_pull_request"],
            QueryKind::Keyword,
        ),
        q(
            "list pr reviews",
            &["github.list_pull_request_reviews"],
            QueryKind::Keyword,
        ),
        q(
            "create github issue",
            &["github.create_issue"],
            QueryKind::Keyword,
        ),
        q(
            "comment on github issue",
            &["github.add_comment"],
            QueryKind::Keyword,
        ),
        q(
            "list commits on branch",
            &["github.list_commits"],
            QueryKind::Keyword,
        ),
        q(
            "publish github release",
            &["github.create_release"],
            QueryKind::Keyword,
        ),
        q(
            "search repository code",
            &["github.search_code"],
            QueryKind::Keyword,
        ),
        q(
            "read file from github repo",
            &["github.get_file_contents"],
            QueryKind::Keyword,
        ),
        q(
            "post a slack message",
            &["slack.post_message"],
            QueryKind::Keyword,
        ),
        q(
            "search slack messages",
            &["slack.search_messages"],
            QueryKind::Keyword,
        ),
        q(
            "list slack channels",
            &["slack.list_channels"],
            QueryKind::Keyword,
        ),
        q(
            "upload file to slack",
            &["slack.upload_file"],
            QueryKind::Keyword,
        ),
        q(
            "create slack channel",
            &["slack.create_channel"],
            QueryKind::Keyword,
        ),
        q(
            "add emoji reaction",
            &["slack.add_reaction"],
            QueryKind::Keyword,
        ),
        q(
            "invite user to slack channel",
            &["slack.invite_user"],
            QueryKind::Keyword,
        ),
        q(
            "create linear issue",
            &["linear.create_issue"],
            QueryKind::Keyword,
        ),
        q(
            "update linear issue status",
            &["linear.update_issue_status"],
            QueryKind::Keyword,
        ),
        q(
            "list linear issues",
            &["linear.list_issues"],
            QueryKind::Keyword,
        ),
        q(
            "assign linear issue",
            &["linear.assign_issue"],
            QueryKind::Keyword,
        ),
        q(
            "create linear project",
            &["linear.create_project"],
            QueryKind::Keyword,
        ),
        q(
            "create jira issue",
            &["jira.create_issue"],
            QueryKind::Keyword,
        ),
        q(
            "transition jira issue",
            &["jira.transition_issue"],
            QueryKind::Keyword,
        ),
        q(
            "search jira with jql",
            &["jira.search_jql"],
            QueryKind::Keyword,
        ),
        q(
            "assign jira ticket",
            &["jira.assign_issue"],
            QueryKind::Keyword,
        ),
        q(
            "run sql query",
            &["postgres.execute_sql"],
            QueryKind::Keyword,
        ),
        q(
            "explain analyze sql",
            &["postgres.explain_query"],
            QueryKind::Keyword,
        ),
        q(
            "list postgres tables",
            &["postgres.list_tables"],
            QueryKind::Keyword,
        ),
        q(
            "create btree index",
            &["postgres.create_index"],
            QueryKind::Keyword,
        ),
        q(
            "vacuum analyze table",
            &["postgres.vacuum_analyze"],
            QueryKind::Keyword,
        ),
        q(
            "upload object to s3",
            &["aws.s3_put_object"],
            QueryKind::Keyword,
        ),
        q(
            "download s3 object",
            &["aws.s3_get_object"],
            QueryKind::Keyword,
        ),
        q(
            "launch ec2 instances",
            &["aws.ec2_run_instances"],
            QueryKind::Keyword,
        ),
        q(
            "create iam role",
            &["aws.iam_create_role"],
            QueryKind::Keyword,
        ),
        q(
            "query cloudwatch metrics",
            &["aws.cloudwatch_get_metrics"],
            QueryKind::Keyword,
        ),
        q(
            "invoke lambda function",
            &["aws.lambda_invoke"],
            QueryKind::Keyword,
        ),
        q(
            "create rds snapshot",
            &["aws.rds_create_snapshot"],
            QueryKind::Keyword,
        ),
        q(
            "apply kubernetes manifest",
            &["k8s.apply_manifest"],
            QueryKind::Keyword,
        ),
        q(
            "list kubernetes pods",
            &["k8s.get_pods"],
            QueryKind::Keyword,
        ),
        q(
            "rollout restart deployment",
            &["k8s.rollout_restart"],
            QueryKind::Keyword,
        ),
        q(
            "scale kubernetes deployment",
            &["k8s.scale_deployment"],
            QueryKind::Keyword,
        ),
        q("get pod logs", &["k8s.get_logs"], QueryKind::Keyword),
        q(
            "send gmail email",
            &["gmail.send_email"],
            QueryKind::Keyword,
        ),
        q(
            "search gmail inbox",
            &["gmail.search_messages"],
            QueryKind::Keyword,
        ),
        q(
            "create gmail draft",
            &["gmail.create_draft"],
            QueryKind::Keyword,
        ),
        q(
            "create calendar event",
            &["calendar.create_event"],
            QueryKind::Keyword,
        ),
        q(
            "find meeting availability",
            &["calendar.find_availability"],
            QueryKind::Keyword,
        ),
        q(
            "create salesforce lead",
            &["salesforce.create_lead"],
            QueryKind::Keyword,
        ),
        q(
            "update opportunity stage",
            &["salesforce.update_opportunity"],
            QueryKind::Keyword,
        ),
        q(
            "search salesforce accounts",
            &["salesforce.search_accounts"],
            QueryKind::Keyword,
        ),
        q(
            "log salesforce call activity",
            &["salesforce.log_activity"],
            QueryKind::Keyword,
        ),
        q(
            "query datadog metrics",
            &["datadog.query_metrics"],
            QueryKind::Keyword,
        ),
        q(
            "create datadog monitor",
            &["datadog.create_monitor"],
            QueryKind::Keyword,
        ),
        q(
            "search datadog logs",
            &["datadog.search_logs"],
            QueryKind::Keyword,
        ),
        q(
            "list sentry issues",
            &["sentry.list_issues"],
            QueryKind::Keyword,
        ),
        q(
            "resolve sentry issue",
            &["sentry.resolve_issue"],
            QueryKind::Keyword,
        ),
        q(
            "register sentry release",
            &["sentry.create_release"],
            QueryKind::Keyword,
        ),
        // Paraphrases (the point of hybrid retrieval)
        q(
            "refund a duplicate card charge",
            &["stripe.create_refund"],
            QueryKind::Paraphrase,
        ),
        q(
            "give the customer their money back for a double billed payment",
            &["stripe.create_refund"],
            QueryKind::Paraphrase,
        ),
        q(
            "charge the customer's card and collect funds",
            &["stripe.create_payment_intent"],
            QueryKind::Paraphrase,
        ),
        q(
            "finish capturing a previously authorized card payment",
            &["stripe.capture_payment"],
            QueryKind::Paraphrase,
        ),
        q(
            "stop recurring billing for this subscriber",
            &["stripe.cancel_subscription"],
            QueryKind::Paraphrase,
        ),
        q(
            "file an out of pocket report so I can get paid back",
            &["ramp.submit_expense"],
            QueryKind::Paraphrase,
        ),
        q(
            "spin up a merchant-locked virtual spend card with a limit",
            &["ramp.issue_virtual_card"],
            QueryKind::Paraphrase,
        ),
        q(
            "kill the card so it cannot authorize anything else",
            &["ramp.freeze_card"],
            QueryKind::Paraphrase,
        ),
        q(
            "open a github pr and request reviewers",
            &["github.create_pull_request", "github.request_reviewers"],
            QueryKind::Paraphrase,
        ),
        q(
            "squash merge the approved branch into main",
            &["github.merge_pull_request"],
            QueryKind::Paraphrase,
        ),
        q(
            "ping the team in slack that the deploy finished",
            &["slack.post_message"],
            QueryKind::Paraphrase,
        ),
        q(
            "file a bug on the payments team board in linear",
            &["linear.create_issue"],
            QueryKind::Paraphrase,
        ),
        q(
            "move the jira ticket to done",
            &["jira.transition_issue"],
            QueryKind::Paraphrase,
        ),
        q(
            "why is this sql query slow, show me the planner plan",
            &["postgres.explain_query"],
            QueryKind::Paraphrase,
        ),
        q(
            "put this file into the bucket",
            &["aws.s3_put_object"],
            QueryKind::Paraphrase,
        ),
        q(
            "k8s rollout restart the payments deploy",
            &["k8s.rollout_restart"],
            QueryKind::Paraphrase,
        ),
        q(
            "bump the replica count on the api deployment",
            &["k8s.scale_deployment"],
            QueryKind::Paraphrase,
        ),
        q(
            "email finance the month-end close notes",
            &["gmail.send_email"],
            QueryKind::Paraphrase,
        ),
        q(
            "book a 30 minute meeting when everyone is free",
            &["calendar.find_availability", "calendar.create_event"],
            QueryKind::Paraphrase,
        ),
        q(
            "advance the deal to negotiation and set the amount",
            &["salesforce.update_opportunity"],
            QueryKind::Paraphrase,
        ),
        q(
            "page on-call if p99 latency exceeds 200ms",
            &["datadog.create_monitor"],
            QueryKind::Paraphrase,
        ),
        q(
            "mark this production error as resolved in sentry",
            &["sentry.resolve_issue"],
            QueryKind::Paraphrase,
        ),
        // Typos / abbreviations
        q(
            "refnd card chrage",
            &["stripe.create_refund"],
            QueryKind::Typo,
        ),
        q(
            "refnd dup stripe chrg",
            &["stripe.create_refund"],
            QueryKind::Typo,
        ),
        q(
            "strpe rfnd duplciate chrge",
            &["stripe.create_refund"],
            QueryKind::Typo,
        ),
        q(
            "k8s pod crashloop restart",
            &["k8s.rollout_restart"],
            QueryKind::Abbrev,
        ),
        q(
            "freeze suspicious vendor payout",
            &["ramp.block_vendor_payout"],
            QueryKind::Paraphrase,
        ),
        q(
            "block shady vendor payout",
            &["ramp.block_vendor_payout"],
            QueryKind::Paraphrase,
        ),
        q(
            "paymnt intnt create",
            &["stripe.create_payment_intent"],
            QueryKind::Typo,
        ),
        q(
            "reimburse employe expens",
            &["ramp.reimburse_employee"],
            QueryKind::Typo,
        ),
        q(
            "virutal card isue",
            &["ramp.issue_virtual_card"],
            QueryKind::Typo,
        ),
        q(
            "githb pull reqest",
            &["github.create_pull_request"],
            QueryKind::Typo,
        ),
        q(
            "kuberentes rolllout restar",
            &["k8s.rollout_restart"],
            QueryKind::Typo,
        ),
        q(
            "postgress explian query",
            &["postgres.explain_query"],
            QueryKind::Typo,
        ),
        q(
            "datadog moniter alert",
            &["datadog.create_monitor"],
            QueryKind::Typo,
        ),
        q(
            "salesforece oprtunity update",
            &["salesforce.update_opportunity"],
            QueryKind::Typo,
        ),
        q("slak post mesage", &["slack.post_message"], QueryKind::Typo),
        q(
            "tx refund duplicate",
            &["stripe.create_refund"],
            QueryKind::Abbrev,
        ),
        q(
            "auth then capture the tx",
            &["stripe.capture_payment", "stripe.create_payment_intent"],
            QueryKind::Abbrev,
        ),
        q(
            "inv void customer",
            &["stripe.void_invoice"],
            QueryKind::Abbrev,
        ),
        q(
            "acct search in crm",
            &["salesforce.search_accounts"],
            QueryKind::Abbrev,
        ),
        q(
            "open a pr",
            &["github.create_pull_request"],
            QueryKind::Abbrev,
        ),
        q("k8s get pods", &["k8s.get_pods"], QueryKind::Abbrev),
        q("s3 put object", &["aws.s3_put_object"], QueryKind::Abbrev),
        q(
            "iam create role",
            &["aws.iam_create_role"],
            QueryKind::Abbrev,
        ),
        q(
            "sql vacuum",
            &["postgres.vacuum_analyze"],
            QueryKind::Abbrev,
        ),
        q(
            "gh merge pr",
            &["github.merge_pull_request"],
            QueryKind::Abbrev,
        ),
        // Disambiguation
        q(
            "create a linear issue not a jira ticket",
            &["linear.create_issue"],
            QueryKind::Disambiguate,
        ),
        q(
            "create a jira bug in ENG not linear",
            &["jira.create_issue"],
            QueryKind::Disambiguate,
        ),
        q(
            "comment on the github pull request not slack",
            &["github.add_comment"],
            QueryKind::Disambiguate,
        ),
        q(
            "search slack history not gmail",
            &["slack.search_messages"],
            QueryKind::Disambiguate,
        ),
        q(
            "query datadog metrics not cloudwatch",
            &["datadog.query_metrics"],
            QueryKind::Disambiguate,
        ),
        q(
            "fetch kubernetes pod logs not datadog logs",
            &["k8s.get_logs"],
            QueryKind::Disambiguate,
        ),
        q(
            "create a gmail draft do not send yet",
            &["gmail.create_draft"],
            QueryKind::Disambiguate,
        ),
        q(
            "list ramp transactions not stripe charges",
            &["ramp.list_transactions"],
            QueryKind::Disambiguate,
        ),
    ]
}

fn q(text: &'static str, relevant: &'static [&'static str], kind: QueryKind) -> LabeledQuery {
    LabeledQuery {
        text,
        relevant,
        kind,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_scales_and_is_deterministic() {
        let a = generate_catalog(500);
        let b = generate_catalog(500);
        assert_eq!(a.len(), 500);
        assert_eq!(a[0].qualified_name(), b[0].qualified_name());
        assert_eq!(a[499].qualified_name(), b[499].qualified_name());
        let big = generate_catalog(5000);
        assert_eq!(big.len(), 5000);
        assert_eq!(big[0].qualified_name(), "stripe.create_refund");
    }

    #[test]
    fn eval_suite_size() {
        let qs = labeled_queries();
        assert!(qs.len() >= 100, "{}", qs.len());
        let tools = generate_catalog(500);
        for q in &qs {
            for name in q.relevant {
                assert!(
                    tools.iter().any(|t| t.qualified_name() == *name),
                    "missing {name}"
                );
            }
        }
    }
}
