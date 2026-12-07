# Deployment: Workstation + Server cluster

This document covers running Maestro on two machines and letting them
share work — the scenario described in the Deepseek "Bündelung von
Server und Workstation" note.

## Topology

```
   +-------------------------+              +-----------------------+
   | Workstation             |              | Server                |
   | (Workstation-PC)        |              | (Server-PC)           |
   |                         |              |                       |
   | 2x Xeon Gold 6134       |              | 2x Xeon E5-2630 v2    |
   | 32 threads, 256 GB DDR4 |              | 24 threads, 224 GB    |
   | 2x Quadro RTX 6000      |              | 2x Tesla P4 (SM 6.1)  |
   |                         |              |                       |
   | maestro_unified_daemon  |  ===HMAC=== |                       |
   | (local pipe always on)  |  ====TCP====>  maestro_unified_daemon|
   |                         |              | (TCP + local pipe)    |
   | Saho_Gist training:     |              |                       |
   |  - GPU agents (RTX 6000)|              | CPU-only agents       |
   |  - some CPU agents      |              | (offloaded MatMul +   |
   |    (offload to server)  |              |  attention via TCP)   |
   +-------------------------+              +-----------------------+
                                             port 9100, auth_token
```

Goals:

1. The workstation does the heavy GPU lifting and runs the training
   driver (`run_multi_demo.py`).
2. Whenever a CPU agent's `MaestroLinear.forward` runs, it can be told
   to use the *server* instead of the local pipe — the server's 24
   cores chew through MatMul while the workstation's CPU stays free for
   torch overhead and tokenisation.
3. Both daemons run independently; if the server is down the training
   falls back to the workstation's local daemon (or to plain torch).

## Step 1 — Build and install on both machines

1. Build the daemon (CMake + OpenBLAS recommended). The binary is
   self-contained thanks to `-static -static-libgcc -static-libstdc++`.
2. Copy these files to `C:\maestro_unified\` (or any path) on each
   machine:

       maestro_unified_daemon.exe
       maestro_unified_gpu_worker.py
       maestro_unified_client.py
       maestro_training_helpers.py
       config.json                  (workstation)
       config.server.json           (server)
       requirements.txt

3. `pip install -r requirements.txt` on both. Install the right
   `torch` and `llama-cpp-python` wheels for the local CUDA version.

## Step 2 — Configure the server daemon

Edit `config.server.json`:

```jsonc
{
  "cpu_pool_threads":  20,            // E5-2630 v2: 24 threads, keep 4 free
  "tensor_cache_gb":   96,            // big cache; we have 224 GB RAM
  "tcp": {
    "enabled":    true,
    "bind_addr":  "0.0.0.0",
    "bind_port":  9100,
    "auth_token": "<paste a strong secret here>"  // see below
  }
}
```

Generate a strong secret on **either** machine:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Save the same token in `config.server.json` and remember it for the
client side. The token never crosses the wire — only an HMAC of a
server-issued nonce does.

Optional: open the firewall port locally. Don't expose 9100 to the
public internet — the HMAC keeps random attackers out, but the daemon
still wasn't designed for hostile-network conditions.

```powershell
New-NetFirewallRule -DisplayName "Maestro TCP" -Direction Inbound `
                    -LocalPort 9100 -Protocol TCP -Action Allow `
                    -RemoteAddress 192.168.1.0/24
```

Adjust `RemoteAddress` to your LAN.

## Step 3 — Start the server daemon

```powershell
cd C:\maestro_unified
.\maestro_unified_daemon.exe --config .\config.server.json --transport tcp
```

You should see something like:

```
[..  INFO ] starting maestro-unified 2.0.0 PRO
[..  INFO ] hardware: Intel(R) Xeon(R) CPU E5-2630 v2 @ 2.60GHz, 12 physical / 24 logical
[..  INFO ] services: RAM=on CPU=on GPU=on
[..  INFO ] listening on \\.\pipe\maestro_unified
[..  INFO ] TCP listener on 0.0.0.0:9100 (auth required)
```

Test from the workstation:

```powershell
$env:MAESTRO_TCP_AUTH_TOKEN = "<the token>"
python test_unified.py --tcp 10.0.0.42:9100
```

If T1-T5 pass, the link is healthy.

## Step 4 — Configure the workstation training

Two patterns work, depending on which agents you want to offload.

### Pattern A — global offload via env vars

The simplest pattern: tell every `MaestroLinear` in the training run
to use the server.

```powershell
$env:MAESTRO_ENDPOINT  = "tcp://10.0.0.42:9100"
$env:MAESTRO_TCP_AUTH_TOKEN = "<the token>"
python run_multi_demo.py
```

`get_default_client()` reads both env vars at first use and opens a
pooled TCP connection. GPU agents are unaffected (they always run
locally on torch.cuda).

### Pattern B — per-agent endpoint (mixed local + remote CPU)

When you want some CPU agents local and others remote, extend
`MODEL_DEVICES` with a third column and consume it in
`MultiGISTAgent._enable_maestro_cpu`:

```python
# in run_multi_demo.py
MODEL_DEVICES = [
    ("LiquidAI/LFM2-350M-Extract",          "cuda:1", None),
    ("HuggingFaceTB/SmolLM-135M",           "cuda:0", None),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "cuda:1", None),
    # CPU agents offloaded to the server:
    ("D:/trained_models/Pico-OpenLAiNN-100M","cpu",   "tcp://10.0.0.42:9100"),
    ("UUFO-Aigis/Planck-OpenLAiNN-50M",      "cpu",   "tcp://10.0.0.42:9100"),
    # Local CPU fallback:
    ("MiniLLM/MiniPLM-Qwen-200M",           "cpu",    None),
]
```

In `gist_multi_agent.py`, pass the endpoint into the agent config and on
to `MaestroLinear`:

```python
# config gets a maestro_endpoint key
cfg["maestro_endpoint"] = endpoint   # may be None
cfg["maestro_auth"]     = os.environ.get("MAESTRO_TCP_AUTH_TOKEN", "")

# In _enable_maestro_cpu:
def _enable_maestro_cpu(self):
    from maestro_unified_client import MaestroUnifiedClient
    from maestro_training_helpers import replace_linear_with_maestro

    endpoint = self.config.get("maestro_endpoint") or "pipe://"
    token    = self.config.get("maestro_auth", "")
    # Build a dedicated client and stash it on MaestroLinear._client_singleton
    # so this agent's layers use that one. (We do NOT touch the global
    # default client because other agents might want the local pipe.)
    from maestro_training_helpers import MaestroLinear
    if not hasattr(self, "_maestro_client"):
        self._maestro_client = MaestroUnifiedClient(endpoint, auth_token=token)
        if not self._maestro_client.ping():
            logger.warning("agent %d: daemon at %s unreachable, falling back",
                           self.agent_id, endpoint)
            return
    n = replace_linear_with_maestro(self.model)
    logger.info("agent %d: %d Linear layers via %s",
                self.agent_id, n, endpoint)
```

(Pattern B requires a small extension to `MaestroLinear` so each
instance can hold a private client. For most cases Pattern A is
enough; Pattern B is documented for completeness.)

## Step 5 — Monitor

The CTL service answers from both daemons:

```python
from maestro_unified_client import MaestroUnifiedClient
cli = MaestroUnifiedClient("tcp://10.0.0.42:9100", auth_token=tok)
print(cli.health())
print(cli.snapshot())
```

If `http.enabled=true` in `config.server.json`:

```
curl http://10.0.0.42:9101/health
curl http://10.0.0.42:9101/metrics
```

The `/metrics` output is Prometheus-formatted and can be scraped
without extra adapters.

## Failure handling

- **Server down**: TCP `connect()` fails, `MaestroUnifiedClient`
  raises `MaestroDaemonUnavailable`. `MaestroLinear` catches it and
  falls back to torch on the local CPU. Training continues — just
  slower for that agent. When the server is back up,
  `close_default_client()` (or a process restart) reconnects.
- **Server's GPU worker crashes**: the watchdog there restarts it
  within `gpu_health_interval_s` seconds; clients see one or two
  `UNI_STATUS_NOT_AVAILABLE` responses and then recover.
- **Stale tensor cache** (rare): if you stop and restart the server
  daemon, its tensor cache is empty but the workstation's
  `MaestroLinear` still believes its uploaded ids are valid.
  Forward then fails with `UNI_STATUS_NOT_FOUND`; `MaestroLinear`
  catches that, invalidates the local cache, re-uploads on the next
  call.

## Hardening checklist before exposing the TCP listener

- Strong auth token (≥32 random bytes, `token_urlsafe(48)`).
- Bind to the LAN interface, not `0.0.0.0`, unless you trust the LAN.
- Inbound firewall rule limited to the workstation's IP.
- Rotating log file enabled (`log_max_mb`, `log_backups`).
- Run as a scheduled task so the watchdog stays alive after logoff.
- Consider TLS-terminating in front (Caddy, nginx) if it ever leaves
  the LAN. The daemon's auth is HMAC-only; it doesn't encrypt the
  channel.
