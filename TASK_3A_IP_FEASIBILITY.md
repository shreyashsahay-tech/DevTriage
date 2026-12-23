# Task 3A — Temporary IP Feasibility Diagnostic

This branch (`task-3a-ip-feasibility`) contains a temporary, isolated Streamlit app for checking whether Streamlit Community Cloud exposes a stable, distinguishable network identity through `st.context.ip_address`.

It is **not** part of the public DevTriage application. The production deployment must remain connected to the `main` branch with entrypoint `app.py`.

## Files on this branch

- `ip_feasibility_app.py` — temporary diagnostic entrypoint.
- `ai/ip_feasibility.py` — private in-memory IP handling, admin verification, and paired-comparison logic.
- `tests/test_ip_feasibility.py` — synthetic-IP and application tests.

The diagnostic never reads forwarded headers or cookies, never displays or logs raw IP values, and never persists comparison state to Redis, databases, files, or cookies. Pending paired-comparison entries store only an HMAC digest in process-local memory for at most 60 seconds, with a bounded default capacity of 100 pending entries per worker.

## Deploy as a separate Streamlit Community Cloud app

1. Commit and push the `task-3a-ip-feasibility` branch. Do not merge it into `main`.
2. In Streamlit Community Cloud, create a **new, separate app** using:
   - Repository: the DevTriage repository.
   - Branch: `task-3a-ip-feasibility`.
   - Main file path: `ip_feasibility_app.py`.
   - A separate app URL/subdomain that is not the production DevTriage URL.
3. In the temporary app's Advanced settings / Secrets, add only these two temporary root-level secrets, each generated randomly and independently:

   - `IP_FEASIBILITY_ADMIN_PASSWORD` — a randomly generated admin password of **at least 32 characters**. Do not reuse a personal or production password.
   - `IP_FEASIBILITY_HMAC_SECRET` — a separate randomly generated HMAC secret. Do not reuse the admin password or any production secret.

   Generate each value locally with a CSPRNG (for example, `python -c "import secrets; print(secrets.token_urlsafe(32))"`), then paste it directly into the temporary app's Secrets. Do not commit secrets, paste them into chat, or place them in URL/query parameters. Rotate both values if either may have been exposed.

```toml
IP_FEASIBILITY_ADMIN_PASSWORD = "replace_with_a_randomly_generated_admin_password_of_at_least_32_characters"
IP_FEASIBILITY_HMAC_SECRET = "replace_with_a_separately_generated_random_hmac_secret"
```

   If Streamlit Community Cloud offers app access restrictions (for example, a private app or viewer allowlist), enable the strictest available option for the temporary app and never share its URL publicly.

4. Do **not** configure `GEMINI_API_KEY`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `AI_PROVIDER`, or any other production credential on the temporary app.
5. Keep the existing production Community Cloud app connected to `main` and entrypoint `app.py`. Do not change its branch, entrypoint, or secrets.
6. Do not deploy automatically as part of implementation; the owner performs deployment after review.

## Run the verification

1. Open the temporary app URL. Before authentication, only the admin password gate is shown; no IP value is read and no diagnostic status is shown.
2. Unlock with the temporary admin password.
3. In **Session A** on network A, confirm **Session signal** shows `available` or `unavailable`.
4. Select **Start paired comparison** and copy the short-lived pair code (expires after 60 seconds).
5. Open a **fresh session** on the same network (new tab/browser/incognito window), unlock, enter the pair code, and select **Compare this session**.
   - `same` means the two sessions produced the same transient identity.
   - `different` means they differed.
   - `inconclusive` means the pending code expired, was already used, was not created because the worker's pending-comparison capacity was full, or the sessions reached different workers/processes.
6. Repeat with a fresh pair code across a second independent network (for example, home broadband and a mobile hotspot) to check whether identities differ across networks.
7. Record only the displayed statuses. Do not record or share IP addresses, hashes, or other network identifiers.

Expected interpretation:

- `same` within one network and `different` across networks suggests a usable, distinguishable client/egress identity, subject to NAT/VPN/proxy caveats.
- `unavailable` everywhere means the signal cannot be used.
- `same` across unrelated networks suggests a shared platform proxy identity and is not suitable for per-visitor quotas.
- Unstable results across fresh sessions indicate load-balancer, proxy, or address rotation issues.

## Cleanup after the experiment

1. **Delete the temporary Community Cloud app** from the Streamlit Community Cloud dashboard. Confirm the production DevTriage app is still connected to `main` / `app.py` and is unchanged.
2. **Delete the temporary secrets.** Remove the temporary app's `IP_FEASIBILITY_ADMIN_PASSWORD` and `IP_FEASIBILITY_HMAC_SECRET` values. If either value may have been exposed, rotate/revoke it.
3. **Delete the temporary Git branch.**
   - Switch to production and remove the local branch:

     ```powershell
     git switch main
     git branch -D task-3a-ip-feasibility
     ```

   - If the branch was pushed, remove the remote branch from the repository host or with:

     ```powershell
     git push origin --delete task-3a-ip-feasibility
     ```

   - Confirm no temporary branch remains:

     ```powershell
     git branch -a
     ```

4. **Verify production `main` contains no diagnostic code.** On `main`:

   ```powershell
   git grep -n "ip_feasibility\|ip_feasibility_app\|IP_FEASIBILITY_" main
   ```

   This must produce no matches. Also confirm `git log main -- ip_feasibility_app.py ai/ip_feasibility.py tests/test_ip_feasibility.py TASK_3A_IP_FEASIBILITY.md` shows no commits and that the production Community Cloud app remains on `main` with `app.py`.
