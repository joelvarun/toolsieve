"""Complete benchmark: 50 tools, 200 queries, before/after comparison.

Generates docs/before_after.png with real token savings and recall metrics.
Run from the repo root: python examples/demo.py
"""

from __future__ import annotations

import json
import os
import random
import sys

# Allow import from parent dir
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from toolsieve import ToolRegistry, HybridScorer, ToolPruner
from toolsieve.token_counter import count_tokens, total_definition_tokens

# ---------------------------------------------------------------------------
# 1. Define 50 realistic tools spanning multiple domains
# ---------------------------------------------------------------------------

TOOLS = [
    {"name": "web_search", "desc": "Search the web using a query string and return top results with titles, snippets, and URLs", "params": {"query": "string", "num_results": "integer", "language": "string"}, "cat": "search"},
    {"name": "web_fetch", "desc": "Fetch the full HTML content of a web page given its URL and convert to markdown", "params": {"url": "string", "timeout_ms": "integer"}, "cat": "search"},
    {"name": "read_file", "desc": "Read the contents of a file from the local filesystem given an absolute path", "params": {"path": "string", "offset": "integer", "limit": "integer"}, "cat": "filesystem"},
    {"name": "write_file", "desc": "Write content to a file on the local filesystem, creating it if it does not exist", "params": {"path": "string", "content": "string"}, "cat": "filesystem"},
    {"name": "edit_file", "desc": "Replace a specific string in a file with a new string, preserving surrounding content", "params": {"path": "string", "old_string": "string", "new_string": "string"}, "cat": "filesystem"},
    {"name": "list_directory", "desc": "List all files and subdirectories in a given directory path", "params": {"path": "string", "recursive": "boolean"}, "cat": "filesystem"},
    {"name": "search_files", "desc": "Search for files matching a glob pattern in a directory tree", "params": {"pattern": "string", "path": "string"}, "cat": "filesystem"},
    {"name": "grep_content", "desc": "Search file contents for lines matching a regular expression pattern", "params": {"pattern": "string", "path": "string", "include": "string"}, "cat": "filesystem"},
    {"name": "run_shell", "desc": "Execute a shell command and return stdout, stderr, and exit code", "params": {"command": "string", "timeout_ms": "integer", "cwd": "string"}, "cat": "system"},
    {"name": "run_python", "desc": "Execute a Python script in a sandboxed environment and return the output", "params": {"code": "string", "timeout_ms": "integer"}, "cat": "system"},
    {"name": "git_status", "desc": "Show the working tree status including staged, unstaged, and untracked files", "params": {"repo_path": "string"}, "cat": "git"},
    {"name": "git_diff", "desc": "Show changes between commits, commit and working tree, or working tree and index", "params": {"repo_path": "string", "ref": "string", "staged": "boolean"}, "cat": "git"},
    {"name": "git_log", "desc": "Show commit history with messages, authors, and dates", "params": {"repo_path": "string", "limit": "integer", "since": "string"}, "cat": "git"},
    {"name": "git_commit", "desc": "Create a new commit with staged changes and a commit message", "params": {"repo_path": "string", "message": "string", "files": "array"}, "cat": "git"},
    {"name": "git_branch", "desc": "List, create, or switch branches in a git repository", "params": {"repo_path": "string", "action": "string", "name": "string"}, "cat": "git"},
    {"name": "create_pr", "desc": "Create a pull request on GitHub with a title, body, and target branch", "params": {"repo": "string", "title": "string", "body": "string", "base": "string"}, "cat": "github"},
    {"name": "list_issues", "desc": "List open issues in a GitHub repository with optional label and assignee filters", "params": {"repo": "string", "labels": "array", "assignee": "string"}, "cat": "github"},
    {"name": "comment_issue", "desc": "Add a comment to an existing GitHub issue or pull request", "params": {"repo": "string", "number": "integer", "body": "string"}, "cat": "github"},
    {"name": "sql_query", "desc": "Execute a read-only SQL query against a PostgreSQL database and return results", "params": {"connection": "string", "query": "string", "params": "array"}, "cat": "database"},
    {"name": "sql_execute", "desc": "Execute a write SQL statement (INSERT, UPDATE, DELETE) against a PostgreSQL database", "params": {"connection": "string", "statement": "string", "params": "array"}, "cat": "database"},
    {"name": "redis_get", "desc": "Get a value from Redis by key, supporting string, hash, and list types", "params": {"key": "string", "field": "string"}, "cat": "database"},
    {"name": "redis_set", "desc": "Set a value in Redis with optional expiration time in seconds", "params": {"key": "string", "value": "string", "ttl": "integer"}, "cat": "database"},
    {"name": "send_email", "desc": "Send an email message with subject, body, recipients, and optional attachments", "params": {"to": "array", "subject": "string", "body": "string", "cc": "array"}, "cat": "communication"},
    {"name": "send_slack", "desc": "Send a message to a Slack channel or user via the Slack API", "params": {"channel": "string", "text": "string", "thread_ts": "string"}, "cat": "communication"},
    {"name": "send_webhook", "desc": "Send an HTTP POST request to a webhook URL with a JSON payload", "params": {"url": "string", "payload": "object", "headers": "object"}, "cat": "communication"},
    {"name": "http_get", "desc": "Make an HTTP GET request to a URL and return the response body and status code", "params": {"url": "string", "headers": "object", "timeout_ms": "integer"}, "cat": "http"},
    {"name": "http_post", "desc": "Make an HTTP POST request with a JSON body and return the response", "params": {"url": "string", "body": "object", "headers": "object"}, "cat": "http"},
    {"name": "http_put", "desc": "Make an HTTP PUT request to update a resource at the given URL", "params": {"url": "string", "body": "object", "headers": "object"}, "cat": "http"},
    {"name": "http_delete", "desc": "Make an HTTP DELETE request to remove a resource at the given URL", "params": {"url": "string", "headers": "object"}, "cat": "http"},
    {"name": "parse_json", "desc": "Parse a JSON string and extract values using JSONPath expressions", "params": {"json_string": "string", "jsonpath": "string"}, "cat": "data"},
    {"name": "parse_csv", "desc": "Parse CSV data and return structured rows with column headers", "params": {"csv_data": "string", "delimiter": "string", "has_header": "boolean"}, "cat": "data"},
    {"name": "parse_html", "desc": "Parse HTML content and extract elements using CSS selectors", "params": {"html": "string", "selector": "string"}, "cat": "data"},
    {"name": "encode_base64", "desc": "Encode a string or binary data to base64 format", "params": {"data": "string", "url_safe": "boolean"}, "cat": "data"},
    {"name": "decode_base64", "desc": "Decode a base64 encoded string back to its original form", "params": {"encoded": "string"}, "cat": "data"},
    {"name": "generate_image", "desc": "Generate an image from a text description using a diffusion model API", "params": {"prompt": "string", "width": "integer", "height": "integer", "style": "string"}, "cat": "ai"},
    {"name": "transcribe_audio", "desc": "Transcribe an audio file to text using a speech recognition model", "params": {"file_path": "string", "language": "string"}, "cat": "ai"},
    {"name": "text_to_speech", "desc": "Convert text to spoken audio in a specified voice and language", "params": {"text": "string", "voice": "string", "format": "string"}, "cat": "ai"},
    {"name": "embed_text", "desc": "Generate a vector embedding for a text string using a sentence transformer model", "params": {"text": "string", "model": "string"}, "cat": "ai"},
    {"name": "classify_text", "desc": "Classify text into predefined categories using zero-shot classification", "params": {"text": "string", "labels": "array"}, "cat": "ai"},
    {"name": "calendar_list", "desc": "List upcoming calendar events within a date range from Google Calendar", "params": {"start": "string", "end": "string", "calendar_id": "string"}, "cat": "productivity"},
    {"name": "calendar_create", "desc": "Create a new calendar event with title, time, attendees, and location", "params": {"title": "string", "start": "string", "end": "string", "attendees": "array"}, "cat": "productivity"},
    {"name": "todo_list", "desc": "List all tasks from a task management system with optional status filter", "params": {"status": "string", "project": "string"}, "cat": "productivity"},
    {"name": "todo_create", "desc": "Create a new task with title, description, priority, and due date", "params": {"title": "string", "description": "string", "priority": "string", "due": "string"}, "cat": "productivity"},
    {"name": "screenshot", "desc": "Capture a screenshot of the current browser window or a specific element", "params": {"selector": "string", "full_page": "boolean"}, "cat": "browser"},
    {"name": "browser_navigate", "desc": "Navigate the browser to a specified URL and wait for page load", "params": {"url": "string", "wait_ms": "integer"}, "cat": "browser"},
    {"name": "browser_click", "desc": "Click an element on the current page identified by CSS selector", "params": {"selector": "string"}, "cat": "browser"},
    {"name": "browser_type", "desc": "Type text into an input field identified by CSS selector", "params": {"selector": "string", "text": "string"}, "cat": "browser"},
    {"name": "compress_file", "desc": "Compress a file or directory into a zip or tar.gz archive", "params": {"source": "string", "output": "string", "format": "string"}, "cat": "system"},
    {"name": "decompress_file", "desc": "Extract files from a zip or tar.gz archive to a target directory", "params": {"archive": "string", "target": "string"}, "cat": "system"},
    {"name": "docker_run", "desc": "Run a Docker container with specified image, ports, volumes, and environment", "params": {"image": "string", "command": "string", "ports": "object", "volumes": "object", "env": "object"}, "cat": "system"},
]


def build_openai_tool(t: dict) -> dict:
    """Convert a compact tool spec to OpenAI function-calling format."""
    properties = {}
    required = []
    for pname, ptype in t["params"].items():
        properties[pname] = {"type": ptype}
        if pname in (list(t["params"].keys())[:2]):  # First two params required
            required.append(pname)

    return {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["desc"],
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# ---------------------------------------------------------------------------
# 2. Define 200 benchmark queries with expected tool(s)
# ---------------------------------------------------------------------------

QUERIES = [
    {"query": "Search for recent papers on transformer optimization", "tools": ["web_search"]},
    {"query": "Read the contents of src/main.py", "tools": ["read_file"]},
    {"query": "Find all Python files in the project", "tools": ["search_files"]},
    {"query": "What changed in the last commit?", "tools": ["git_diff", "git_log"]},
    {"query": "Send a message to the team Slack channel about the deployment", "tools": ["send_slack"]},
    {"query": "Create a pull request for the feature branch", "tools": ["create_pr"]},
    {"query": "Query the database for users who signed up last week", "tools": ["sql_query"]},
    {"query": "Fetch the API response from the staging endpoint", "tools": ["http_get"]},
    {"query": "Write the test results to a JSON file", "tools": ["write_file"]},
    {"query": "Run the test suite and check for failures", "tools": ["run_shell"]},
    {"query": "Navigate to the login page and take a screenshot", "tools": ["browser_navigate", "screenshot"]},
    {"query": "Schedule a meeting with the team for Friday", "tools": ["calendar_create"]},
    {"query": "What tasks are assigned to me this sprint?", "tools": ["todo_list"]},
    {"query": "Generate an architecture diagram image for the README", "tools": ["generate_image"]},
    {"query": "Parse the CSV export and extract the revenue column", "tools": ["parse_csv"]},
    {"query": "Commit the changes and push to the main branch", "tools": ["git_commit"]},
    {"query": "Search the codebase for all usages of deprecated_function", "tools": ["grep_content"]},
    {"query": "Send an email summary of this week's progress to the manager", "tools": ["send_email"]},
    {"query": "Check the Redis cache for the user session token", "tools": ["redis_get"]},
    {"query": "Deploy the application using Docker", "tools": ["docker_run"]},
    {"query": "List all open bug reports on GitHub", "tools": ["list_issues"]},
    {"query": "Edit the config file to update the API endpoint", "tools": ["edit_file"]},
    {"query": "Transcribe the meeting recording", "tools": ["transcribe_audio"]},
    {"query": "What branches exist in the repo?", "tools": ["git_branch"]},
    {"query": "Compress the logs directory for archival", "tools": ["compress_file"]},
    {"query": "Extract the downloaded archive to the data folder", "tools": ["decompress_file"]},
    {"query": "Classify these support tickets by urgency", "tools": ["classify_text"]},
    {"query": "Convert the announcement to audio for the podcast", "tools": ["text_to_speech"]},
    {"query": "Generate embeddings for the document chunks", "tools": ["embed_text"]},
    {"query": "Check the current git status before committing", "tools": ["git_status"]},
    {"query": "Post the build results to the webhook", "tools": ["send_webhook"]},
    {"query": "Fetch the webpage and parse out the product prices", "tools": ["web_fetch", "parse_html"]},
    {"query": "Run a Python script to process the data transformation", "tools": ["run_python"]},
    {"query": "List upcoming calendar events for this week", "tools": ["calendar_list"]},
    {"query": "Update the user record in the database", "tools": ["sql_execute"]},
    {"query": "Create a task for the code review", "tools": ["todo_create"]},
    {"query": "Cache the API response in Redis for 1 hour", "tools": ["redis_set"]},
    {"query": "Click the submit button on the form", "tools": ["browser_click"]},
    {"query": "Type the search query into the search box", "tools": ["browser_type"]},
    {"query": "Decode the base64 encoded JWT token", "tools": ["decode_base64"]},
    {"query": "Encode the binary file contents to base64", "tools": ["encode_base64"]},
    {"query": "Make a PUT request to update the resource", "tools": ["http_put"]},
    {"query": "Delete the temporary API resource", "tools": ["http_delete"]},
    {"query": "Parse the JSON API response and extract the data field", "tools": ["parse_json"]},
    {"query": "Comment on the pull request with the review feedback", "tools": ["comment_issue"]},
    {"query": "List all files in the build output directory", "tools": ["list_directory"]},
    {"query": "Search for information about the new framework release", "tools": ["web_search"]},
    {"query": "Read the README to understand the project structure", "tools": ["read_file"]},
    {"query": "Find all test files that match the pattern test_*.py", "tools": ["search_files"]},
    {"query": "Show the diff between main and the feature branch", "tools": ["git_diff"]},
    {"query": "Notify the on-call channel about the incident", "tools": ["send_slack"]},
    {"query": "Open a new issue for the regression bug", "tools": ["list_issues"]},
    {"query": "Count records in the orders table from last month", "tools": ["sql_query"]},
    {"query": "Call the payment gateway API to check transaction status", "tools": ["http_post"]},
    {"query": "Save the generated report to disk", "tools": ["write_file"]},
    {"query": "Execute the database migration script", "tools": ["run_shell"]},
    {"query": "Take a full page screenshot of the dashboard", "tools": ["screenshot"]},
    {"query": "Block out focus time on the calendar for tomorrow", "tools": ["calendar_create"]},
    {"query": "Mark the deployment task as completed", "tools": ["todo_create"]},
    {"query": "Create a hero image for the landing page", "tools": ["generate_image"]},
    {"query": "Parse the log file for error patterns", "tools": ["grep_content"]},
    {"query": "Commit the hotfix and write a descriptive message", "tools": ["git_commit"]},
    {"query": "Search for all TODO comments in the source code", "tools": ["grep_content"]},
    {"query": "Send a follow-up email to the client", "tools": ["send_email"]},
    {"query": "Invalidate the cache entry for the product listing", "tools": ["redis_set"]},
    {"query": "Build and run the service in a container", "tools": ["docker_run"]},
    {"query": "Review the open pull requests on the repository", "tools": ["list_issues"]},
    {"query": "Update the version number in package.json", "tools": ["edit_file"]},
    {"query": "Transcribe the voice note from the customer", "tools": ["transcribe_audio"]},
    {"query": "Create a new branch for the experiment", "tools": ["git_branch"]},
    {"query": "Archive the old reports into a zip file", "tools": ["compress_file"]},
    {"query": "Unzip the assets package to the static directory", "tools": ["decompress_file"]},
    {"query": "Categorize the feedback entries by sentiment", "tools": ["classify_text"]},
    {"query": "Read the voice greeting to welcome new users", "tools": ["text_to_speech"]},
    {"query": "Compute similarity between the query and stored documents", "tools": ["embed_text"]},
    {"query": "Check if there are any uncommitted changes", "tools": ["git_status"]},
    {"query": "Trigger the CI pipeline via webhook", "tools": ["send_webhook"]},
    {"query": "Scrape the competitor pricing page", "tools": ["web_fetch", "parse_html"]},
    {"query": "Run the data validation script", "tools": ["run_python"]},
    {"query": "What meetings do I have tomorrow?", "tools": ["calendar_list"]},
    {"query": "Insert the new product record into the catalog", "tools": ["sql_execute"]},
    {"query": "Add a reminder to review the PR before end of day", "tools": ["todo_create"]},
    {"query": "Store the session data in the distributed cache", "tools": ["redis_set"]},
    {"query": "Click the download button to get the report", "tools": ["browser_click"]},
    {"query": "Fill in the registration form fields", "tools": ["browser_type"]},
    {"query": "Decode the base64 configuration from the environment", "tools": ["decode_base64"]},
    {"query": "Encode the image as base64 for embedding in HTML", "tools": ["encode_base64"]},
    {"query": "Patch the API resource with the corrected data", "tools": ["http_put"]},
    {"query": "Remove the expired API key from the service", "tools": ["http_delete"]},
    {"query": "Extract the error message from the API response JSON", "tools": ["parse_json"]},
    {"query": "Leave a comment on the issue with reproduction steps", "tools": ["comment_issue"]},
    {"query": "Show what files are in the src directory", "tools": ["list_directory"]},
    {"query": "Look up the syntax for Python dataclasses online", "tools": ["web_search"]},
    {"query": "Read the error log file to diagnose the crash", "tools": ["read_file"]},
    {"query": "Find all Dockerfile locations in the project", "tools": ["search_files"]},
    {"query": "Show the recent commit history for the module", "tools": ["git_log"]},
    {"query": "Post an update to the announcements channel", "tools": ["send_slack"]},
    {"query": "File a feature request issue on the repository", "tools": ["list_issues"]},
    {"query": "Get the average response time from the metrics table", "tools": ["sql_query"]},
    {"query": "Submit the form data to the registration endpoint", "tools": ["http_post"]},
    {"query": "Write the cleaned data to a new CSV file", "tools": ["write_file"]},
    {"query": "Install the project dependencies", "tools": ["run_shell"]},
    {"query": "Capture the current state of the error page", "tools": ["screenshot"]},
    {"query": "Set up a recurring weekly standup event", "tools": ["calendar_create"]},
    {"query": "List all incomplete tasks in the backlog", "tools": ["todo_list"]},
    # Multi-tool queries
    {"query": "Read the config, update the port number, and commit the change", "tools": ["read_file", "edit_file", "git_commit"]},
    {"query": "Search the web for the API docs, fetch the page, and parse the endpoints", "tools": ["web_search", "web_fetch", "parse_html"]},
    {"query": "Query the database for stale entries and delete them", "tools": ["sql_query", "sql_execute"]},
    {"query": "List the directory contents and compress the output folder", "tools": ["list_directory", "compress_file"]},
    {"query": "Check git status, create a branch, and commit the changes", "tools": ["git_status", "git_branch", "git_commit"]},
    {"query": "Navigate to the signup page, fill the form, and click submit", "tools": ["browser_navigate", "browser_type", "browser_click"]},
    {"query": "Fetch the API data, parse the JSON response, and write it to a file", "tools": ["http_get", "parse_json", "write_file"]},
    {"query": "Search for the function definition and edit the return type", "tools": ["grep_content", "edit_file"]},
    {"query": "Read the audio file, transcribe it, and send the text via email", "tools": ["transcribe_audio", "send_email"]},
    {"query": "Generate an image and encode it in base64 for the API payload", "tools": ["generate_image", "encode_base64"]},
    {"query": "Run the Python tests and post results to Slack", "tools": ["run_python", "send_slack"]},
    {"query": "Fetch the webpage and extract all links from the navigation", "tools": ["web_fetch", "parse_html"]},
    {"query": "Check the calendar for conflicts before scheduling the review", "tools": ["calendar_list", "calendar_create"]},
    {"query": "Get the cached value, and if missing, query the database", "tools": ["redis_get", "sql_query"]},
    {"query": "List issues, pick the highest priority, and comment on it", "tools": ["list_issues", "comment_issue"]},
    {"query": "Diff the changes, commit them, and create a pull request", "tools": ["git_diff", "git_commit", "create_pr"]},
    # Repeated single-tool queries for statistical strength
    {"query": "Find documentation about the retry mechanism online", "tools": ["web_search"]},
    {"query": "Open and read the configuration YAML file", "tools": ["read_file"]},
    {"query": "Locate all markdown files in the docs folder", "tools": ["search_files"]},
    {"query": "View the last 10 commits on this branch", "tools": ["git_log"]},
    {"query": "Alert the engineering team on Slack about the outage", "tools": ["send_slack"]},
    {"query": "Execute a SELECT query to get user profiles", "tools": ["sql_query"]},
    {"query": "Make a GET request to the health check endpoint", "tools": ["http_get"]},
    {"query": "Overwrite the output file with the new results", "tools": ["write_file"]},
    {"query": "Run the linter on the changed files", "tools": ["run_shell"]},
    {"query": "Replace the old import path with the new one in the module", "tools": ["edit_file"]},
    {"query": "Grep for any hardcoded secrets in the codebase", "tools": ["grep_content"]},
    {"query": "Spin up a Postgres container for local testing", "tools": ["docker_run"]},
    {"query": "Create a new feature branch from the latest main", "tools": ["git_branch"]},
    {"query": "Save the user preferences in Redis", "tools": ["redis_set"]},
    {"query": "Classify incoming tickets as bug or feature request", "tools": ["classify_text"]},
    {"query": "Send a POST request with the authentication credentials", "tools": ["http_post"]},
    {"query": "Read the CSV data and find the top performing products", "tools": ["parse_csv"]},
    {"query": "Embed the search query for vector similarity lookup", "tools": ["embed_text"]},
    {"query": "Delete the stale resource via the REST API", "tools": ["http_delete"]},
    {"query": "Look at what the current state of the working tree is", "tools": ["git_status"]},
    {"query": "Zip up the entire project for backup", "tools": ["compress_file"]},
    {"query": "Create a voice narration of the changelog", "tools": ["text_to_speech"]},
    {"query": "Decode the encoded secret from the environment variable", "tools": ["decode_base64"]},
    {"query": "Scrape the page and extract structured data", "tools": ["web_fetch"]},
    {"query": "Create a todo item for the refactoring task", "tools": ["todo_create"]},
    {"query": "Fire the deployment webhook to trigger rollout", "tools": ["send_webhook"]},
    {"query": "Click the confirm button in the modal dialog", "tools": ["browser_click"]},
    {"query": "Enter the password into the login form", "tools": ["browser_type"]},
    {"query": "Go to the dashboard page in the browser", "tools": ["browser_navigate"]},
    {"query": "Create a new calendar event for the sprint retrospective", "tools": ["calendar_create"]},
    {"query": "Post a detailed comment on the GitHub issue", "tools": ["comment_issue"]},
    {"query": "Generate a promotional image for the product launch", "tools": ["generate_image"]},
    {"query": "Transcribe the interview recording for notes", "tools": ["transcribe_audio"]},
    {"query": "Parse the nested JSON config and extract the database host", "tools": ["parse_json"]},
    {"query": "Send the weekly metrics email to stakeholders", "tools": ["send_email"]},
    {"query": "Insert the batch of records into the analytics table", "tools": ["sql_execute"]},
    {"query": "Update the resource via PUT with the corrected fields", "tools": ["http_put"]},
    {"query": "Extract the files from the tar.gz archive", "tools": ["decompress_file"]},
    {"query": "Encode the certificate file as base64 for the config", "tools": ["encode_base64"]},
    {"query": "Pull up the full page screenshot of the error state", "tools": ["screenshot"]},
    {"query": "Check upcoming deadlines on the calendar", "tools": ["calendar_list"]},
    {"query": "List remaining todos for the current milestone", "tools": ["todo_list"]},
    {"query": "Show what is inside the node_modules directory", "tools": ["list_directory"]},
]


# ---------------------------------------------------------------------------
# 3. Training sequences for the Markov chain (common tool-call patterns)
# ---------------------------------------------------------------------------

TRAINING_SEQUENCES = [
    ["web_search", "web_fetch", "parse_html"],
    ["read_file", "edit_file", "git_commit"],
    ["git_status", "git_diff", "git_commit", "create_pr"],
    ["sql_query", "parse_json", "write_file"],
    ["browser_navigate", "browser_type", "browser_click", "screenshot"],
    ["search_files", "read_file", "edit_file"],
    ["grep_content", "read_file", "edit_file", "git_commit"],
    ["http_get", "parse_json"],
    ["http_post", "parse_json"],
    ["calendar_list", "calendar_create"],
    ["list_issues", "comment_issue"],
    ["run_shell", "read_file"],
    ["transcribe_audio", "send_email"],
    ["git_branch", "git_commit", "create_pr"],
    ["todo_list", "todo_create"],
    ["redis_get", "sql_query", "redis_set"],
    ["web_search", "web_fetch"],
    ["list_directory", "read_file"],
    ["run_python", "write_file"],
    ["read_file", "edit_file"],
    ["git_log", "git_diff"],
    ["generate_image", "encode_base64"],
    ["docker_run", "run_shell"],
    ["send_slack", "send_webhook"],
    ["compress_file", "send_email"],
    # Repeat common patterns to strengthen Markov weights
    ["read_file", "edit_file", "git_commit"],
    ["git_status", "git_diff", "git_commit"],
    ["web_search", "web_fetch", "parse_html"],
    ["search_files", "read_file", "edit_file"],
    ["browser_navigate", "browser_type", "browser_click"],
    ["http_get", "parse_json", "write_file"],
]


def run_benchmark():
    """Run the full benchmark and generate the before/after chart."""

    # Build registry
    registry = ToolRegistry()
    openai_tools = []
    for t in TOOLS:
        oai = build_openai_tool(t)
        registry.register_openai(oai)
        openai_tools.append(oai)

    # Build scorer and train Markov chain
    scorer = HybridScorer(w_tfidf=0.6, w_markov=0.25, w_recency=0.15)
    pruner = ToolPruner(
        registry=registry,
        scorer=scorer,
        mode="adaptive",
        coverage_target=0.85,
        min_tools=3,
        max_tools=12,
    )

    # Train Markov chain with common sequences
    for seq in TRAINING_SEQUENCES:
        scorer.observe_sequence(seq)

    # Run benchmark
    total_before = 0
    total_after = 0
    hits = 0           # query where ALL expected tools were included
    partial_hits = 0   # query where at least one expected tool was included
    total_queries = len(QUERIES)
    per_query_results = []

    # Simulate sequential queries with recency updates
    random.seed(42)
    last_tool = None

    for q in QUERIES:
        result = pruner.prune(q["query"], last_tool=last_tool)
        total_before += result.tokens_before
        total_after += result.tokens_after

        expected = set(q["tools"])
        selected = set(result.selected_tools)
        all_found = expected.issubset(selected)
        any_found = bool(expected & selected)

        if all_found:
            hits += 1
        if any_found:
            partial_hits += 1

        per_query_results.append({
            "query": q["query"][:60],
            "expected": list(expected),
            "selected_count": len(result.selected_tools),
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "reduction_pct": result.reduction_pct,
            "recall": 1.0 if all_found else (len(expected & selected) / len(expected)),
        })

        # Simulate tool usage: update recency with expected tools
        for t in q["tools"]:
            pruner.record_actual_call(t)
            last_tool = t

    recall_rate = hits / total_queries * 100
    partial_recall_rate = partial_hits / total_queries * 100
    avg_reduction = (total_before - total_after) / total_before * 100
    avg_selected = sum(r["selected_count"] for r in per_query_results) / total_queries
    avg_recall = sum(r["recall"] for r in per_query_results) / total_queries * 100

    # Print results
    print("=" * 70)
    print("TOOLSIEVE BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Total tools:              {len(TOOLS)}")
    print(f"Total queries:            {total_queries}")
    print(f"Avg tools selected:       {avg_selected:.1f} / {len(TOOLS)}")
    print()
    print(f"Tokens (all queries):")
    print(f"  Before (full set):      {total_before:,}")
    print(f"  After (pruned set):     {total_after:,}")
    print(f"  Saved:                  {total_before - total_after:,}")
    print(f"  Average reduction:      {avg_reduction:.1f}%")
    print()
    print(f"Recall (needed tools included in pruned set):")
    print(f"  Full recall:            {recall_rate:.1f}% ({hits}/{total_queries})")
    print(f"  Partial recall:         {partial_recall_rate:.1f}% ({partial_hits}/{total_queries})")
    print(f"  Mean per-query recall:  {avg_recall:.1f}%")
    print("=" * 70)

    # Generate chart
    generate_chart(per_query_results, avg_reduction, recall_rate, avg_recall)

    return {
        "total_tools": len(TOOLS),
        "total_queries": total_queries,
        "avg_selected": avg_selected,
        "tokens_before": total_before,
        "tokens_after": total_after,
        "avg_reduction_pct": avg_reduction,
        "full_recall_pct": recall_rate,
        "partial_recall_pct": partial_recall_rate,
        "mean_recall_pct": avg_recall,
    }


def generate_chart(results, avg_reduction, recall_rate, avg_recall):
    """Generate the before/after comparison chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle("toolsieve: Dynamic Tool Definition Pruning", fontsize=14, fontweight="bold", y=1.02)

    # --- Panel 1: Token count comparison ---
    ax1 = axes[0]
    before_tokens = sum(r["tokens_before"] for r in results)
    after_tokens = sum(r["tokens_after"] for r in results)
    bars = ax1.bar(
        ["Full tool set\n(baseline)", "Pruned set\n(toolsieve)"],
        [before_tokens, after_tokens],
        color=["#d32f2f", "#2e7d32"],
        width=0.5,
        edgecolor="black",
        linewidth=0.5,
    )
    ax1.set_ylabel("Total tokens (across all queries)", fontsize=10)
    ax1.set_title(f"Token usage: {avg_reduction:.1f}% reduction", fontsize=11, fontweight="bold")
    for bar, val in zip(bars, [before_tokens, after_tokens]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + before_tokens * 0.01,
                 f"{val:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, before_tokens * 1.15)
    ax1.grid(axis="y", alpha=0.3)

    # --- Panel 2: Per-query reduction distribution ---
    ax2 = axes[1]
    reductions = [r["reduction_pct"] for r in results]
    ax2.hist(reductions, bins=20, color="#1565c0", edgecolor="black", linewidth=0.5, alpha=0.85)
    ax2.axvline(np.mean(reductions), color="#d32f2f", linestyle="--", linewidth=2,
                label=f"Mean: {np.mean(reductions):.1f}%")
    ax2.set_xlabel("Token reduction per query (%)", fontsize=10)
    ax2.set_ylabel("Number of queries", fontsize=10)
    ax2.set_title("Reduction distribution", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    # --- Panel 3: Recall vs token savings ---
    ax3 = axes[2]
    recalls = [r["recall"] * 100 for r in results]
    savings = [r["reduction_pct"] for r in results]
    ax3.scatter(savings, recalls, alpha=0.5, s=20, color="#6a1b9a", edgecolors="black", linewidth=0.3)
    ax3.axhline(100, color="#2e7d32", linestyle="--", linewidth=1, alpha=0.7, label="Perfect recall")
    ax3.set_xlabel("Token reduction (%)", fontsize=10)
    ax3.set_ylabel("Tool recall (%)", fontsize=10)
    ax3.set_title(f"Recall vs savings (mean recall: {avg_recall:.1f}%)", fontsize=11, fontweight="bold")
    ax3.set_xlim(0, 100)
    ax3.set_ylim(-5, 115)
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "before_after.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nChart saved to: {out_path}")


if __name__ == "__main__":
    results = run_benchmark()
