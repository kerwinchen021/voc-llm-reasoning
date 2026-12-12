# Repository and publishing

The [project repository](https://github.com/kerwinchen021/voc-llm-reasoning) is public.
To run the project, follow the [demo guide](DEMO.md). For subsequent changes,
clone the existing repository and use task branches with reviewed commits.

The optional helper below was supplied in the original project package. It
only creates a new repository and refuses an existing one, so it is not the
update workflow for the repository above.

The helper uses the GitHub CLI installed and authenticated on **your computer**.
It does not use the chat connection or request a token in chat.

## Requirements

Install Git and GitHub CLI (`gh`). On a Mac with Homebrew already installed,
`brew install gh` installs the CLI. Otherwise follow its official installation
instructions. Installing this package itself installs no software.

## Run

From the extracted project directory:

```bash
bash scripts/publish_github.sh
```

The helper will:

1. Open browser login if no local CLI login works. Select `kerwinchen021`.
2. Check that the authenticated username is exactly `kerwinchen021`.
3. Stop if the named repository already exists; no existing project is overwritten.
4. Copy only the explicit file allowlist, including baseline code, tests and
   configurations, into a fresh local Git directory. Generated outputs and
   downloaded weights/data are excluded.
5. Create `kerwinchen021/voc-llm-reasoning` as **private** and push `main`.
6. Confirm that the remote main commit equals the local commit.

If a different account is active, it stops and prints the switch command.
If a push fails after creation, it prints the retained local directory for
inspection and recovery. It never force-pushes or deletes an existing repository.

Publishing requires your machine's authenticated network connection.
The publishing helper has only been checked for shell syntax in this work;
no authenticated GitHub upload was tested.

## Official command references

- https://cli.github.com/manual/gh_repo_create
- https://cli.github.com/manual/gh_auth_login
- https://cli.github.com/manual/gh_auth_switch
