from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.logging_config import api_logger, main_logger, setup_root_logger
from backend.responses import SafeJSONResponse
from backend.routers import (alphaagent, backtest, code, data, ledger, paper,
                             sentiment, stock, strategy_pool)


# 设置根日志器
setup_root_logger()

# 缺陷 NN（§70.253）：出口统一清洗。Starlette 的 JSONResponse 用
# allow_nan=False 渲染，响应体里一个 NaN/inf 就 ValueError ⇒ 整条请求 500，
# 而这在展示层应该是「没有读数」⇒ 全部路由走 SafeJSONResponse 转 null。
app = FastAPI(title="quant_ui API", version="0.2.1",
              default_response_class=SafeJSONResponse)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router, prefix="/api/data", tags=["data"])
app.include_router(backtest.router, prefix="/api", tags=["backtest"])
app.include_router(ledger.router, prefix="/api/ledger", tags=["ledger"])
app.include_router(paper.router, prefix="/api", tags=["paper"])
app.include_router(code.router, tags=["code"])
app.include_router(sentiment.router)
app.include_router(stock.router, prefix="/api/stock", tags=["stock"])
app.include_router(strategy_pool.router, tags=["strategy-pool"])
app.include_router(alphaagent.router)


# 静态资源后缀：命中则不写 api.log（避免轮询/资源请求淹没日志）
_STATIC_SUFFIXES = (
    ".js", ".css", ".map", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
    ".webp", ".woff", ".woff2", ".ttf", ".eot",
)


def _loggable(path: str) -> bool:
    """健康检查与静态资源不记日志，其余（含门禁 /_gate/*、未知路由）全部记录。

    原判据 `not path.startswith("/")` 恒为 False，导致 api.log 长期零写入，
    405/401 这类问题事后完全无迹可查。
    """
    return path != "/api/health" and not path.endswith(_STATIC_SUFFIXES)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录 HTTP 请求日志，包含请求 ID、耗时、状态码。"""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    
    # 注入 request_id 到 headers，供下游使用
    request.state.request_id = request_id
    
    # 跳过健康检查和静态资源；其余路径（含门禁与未知路由）必须留痕
    path = request.url.path
    if _loggable(path):
        api_logger.info(f"Incoming request: {request.method} {path}")
    
    try:
        response = await call_next(request)
        duration_ms = (time.time() - start_time) * 1000
        
        # 记录响应日志
        if _loggable(path):
            status = response.status_code
            if status >= 400:
                api_logger.warning(
                    f"Request {request_id} {request.method} {path} "
                    f"completed with status {status} in {duration_ms:.0f}ms"
                )
            else:
                api_logger.info(
                    f"Request {request_id} {request.method} {path} "
                    f"completed with status {status} in {duration_ms:.0f}ms"
                )
        
        # 在响应头中添加 request_id
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        main_logger.error(
            f"Request {request_id} {request.method} {path} failed: {e} "
            f"in {duration_ms:.0f}ms",
            exc_info=True
        )
        raise


@app.middleware("http")
async def no_cache_html(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


# ---------- 公网访问门禁（经 Cloudflare Tunnel 暴露时使用） ----------
# 浏览器访问：未授权渲染内置登录页，输对密码种 HttpOnly Cookie（有效期 7 天）；
# 非 HTML 客户端（API/curl）：维持 401 JSON。?key= 查询参数兼容保留。
# 优先读 QUANT_UI_ACCESS_KEY，兼容读取 .env 中的 QUANT_UI_PASSWORD 作为密码口令
_ACCESS_KEY = os.environ.get("QUANT_UI_ACCESS_KEY") or os.environ.get("QUANT_UI_PASSWORD", "")
_ACCESS_COOKIE = "qk"
_ACCESS_MAX_AGE = 7 * 24 * 3600  # 一周免输
_GATE_LOGIN_PATH = "/_gate/login"
# 本机来源(127.0.0.1/::1)是否免密放行。默认 1 = 保持本地开发免登录；
# 经本地反向代理/隧道对外暴露时必须设 0，否则公网请求会被判成本机而静默绕过门禁。
_TRUST_LOOPBACK = os.environ.get("QUANT_UI_TRUST_LOOPBACK", "1").strip() != "0"
if _ACCESS_KEY and _TRUST_LOOPBACK:
    main_logger.warning(
        "访问门禁：本机来源免密放行已启用（QUANT_UI_TRUST_LOOPBACK=1）；"
        "若经本地反向代理/隧道对外暴露，请设置 QUANT_UI_TRUST_LOOPBACK=0"
    )


def _client_host(request: Request) -> str:
    # 经 Tunnel 到达的请求 TCP 对端是本机 cloudflared，须以边缘注入的
    # CF-Connecting-IP 判定真实来源，否则回环直通会放行全部公网流量。
    return request.headers.get("cf-connecting-ip") or (
        request.client.host if request.client else ""
    )


_GATE_LOGIN_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>访问验证 - Quant UI</title>
<style>
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         background:#0f1115; color:#e6e6e6; font-family:system-ui,-apple-system,'Segoe UI',sans-serif; }
  .card { width:min(360px,90vw); padding:32px 28px; border-radius:14px;
          background:#171a21; box-shadow:0 8px 30px rgba(0,0,0,.45); }
  h1 { margin:0 0 6px; font-size:20px; }
  p  { margin:0 0 20px; font-size:13px; color:#8b93a1; }
  input[type=password] { width:100%; box-sizing:border-box; padding:11px 12px; border-radius:8px;
          border:1px solid #2c3340; background:#0f1115; color:#e6e6e6; font-size:15px; outline:none; }
  input[type=password]:focus { border-color:#4c8dff; }
  button { width:100%; margin-top:14px; padding:11px; border:0; border-radius:8px;
           background:#4c8dff; color:#fff; font-size:15px; cursor:pointer; }
  button:hover { background:#3d7bf0; }
  .err { margin:0 0 12px; font-size:13px; color:#ff6b6b; }
</style>
</head>
<body>
<form class="card" method="post" action="/_gate/login">
  <h1>🔒 访问验证</h1>
  <p>请输入访问密码后继续</p>
  __ERR__
  <input type="password" name="password" placeholder="访问密码" autocomplete="current-password" autofocus required>
  <input type="hidden" name="next" value="__NEXT__">
  <button type="submit">进 入</button>
</form>
</body>
</html>"""


def _gate_render(next_path: str, error: bool) -> HTMLResponse:
    esc = next_path.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
    body = _GATE_LOGIN_HTML.replace("__NEXT__", esc)
    body = body.replace("__ERR__", '<p class="err">密码错误，请重试</p>' if error else "")
    # 必须禁缓存：门禁在最外层中间件直接 return，内层 no_cache_html 不会生效，
    # 少了这个头浏览器会缓存登录页，之后拿旧页提交就会出现莫名失败。
    return HTMLResponse(body, status_code=200, headers={"Cache-Control": "no-store"})


def _safe_next(next_path: str) -> str:
    # 只接受站内相对路径，防开放重定向
    return next_path if next_path.startswith("/") and not next_path.startswith("//") else "/"


@app.middleware("http")
async def access_gate(request: Request, call_next):
    if not _ACCESS_KEY:
        return await call_next(request)  # 未配置密钥 = 不启用门禁
    path = request.url.path
    # 登录表单必须最先消化：/_gate/login 不是注册路由，只能在此短路；
    # 一旦被下面的放行判断跳过，POST 会落到业务路由表（静态挂载只收 GET）→ 405 Method Not Allowed
    if path == _GATE_LOGIN_PATH and request.method == "POST":
        try:
            form = await request.form()
            password = str(form.get("password", ""))
            nxt = _safe_next(str(form.get("next") or "/"))
        except Exception:
            password, nxt = "", "/"
        if password == _ACCESS_KEY:
            resp = RedirectResponse(nxt, status_code=303)
            resp.set_cookie(
                _ACCESS_COOKIE,
                _ACCESS_KEY,
                max_age=_ACCESS_MAX_AGE,
                httponly=True,
                samesite="lax",
            )
            return resp
        return _gate_render(nxt, error=True)
    if path == _GATE_LOGIN_PATH:
        # GET（含直接敲地址）始终给登录页，同样不允许落到静态挂载
        return _gate_render("/", error=False)
    if _TRUST_LOOPBACK and _client_host(request) in ("127.0.0.1", "::1"):
        return await call_next(request)
    if path == "/api/health":
        return await call_next(request)
    if request.cookies.get(_ACCESS_COOKIE) == _ACCESS_KEY:
        return await call_next(request)
    provided = request.query_params.get("key", "")
    if provided == _ACCESS_KEY:
        response = await call_next(request)
        response.set_cookie(
            _ACCESS_COOKIE,
            _ACCESS_KEY,
            max_age=_ACCESS_MAX_AGE,
            httponly=True,
            samesite="lax",
        )
        return response
    # 浏览器访问 → 登录页（记住原地址，登录后跳回）；其余 → 401 JSON
    if "text/html" in request.headers.get("accept", ""):
        nxt = path + (f"?{request.url.query}" if request.url.query else "")
        return _gate_render(nxt, error=False)
    return JSONResponse({"detail": "unauthorized"}, status_code=401)


@app.on_event("startup")
def _ensure_db_schema() -> None:
    """确保本地 DuckDB 归档表（backtest_runs/ledger/paper_*）存在，幂等；并按需预启动算力工作池。"""
    from core import sqldb as duck_store
    duck_store.create_schema()
    from backend.alphaagent_service import bootstrap_research_memory
    from core.backtest_archive import backfill_excess_metrics
    bootstrap_research_memory()
    backfill_excess_metrics()

    # 预启动算力工作池（如果环境允许且未禁用）
    if os.environ.get("ALPHA_DISABLE_COMPUTE_POOL", "0").strip() != "1":
        try:
            from alphaagent.compute import get_global_worker_pool
            pool = get_global_worker_pool()
            pool.start()
            main_logger.info("算力工作池在应用启动时成功就绪")
        except Exception as exc:  # noqa: BLE001
            main_logger.warning("算力工作池启动跳过或失败（将自动回落本地计算）: %s", exc)


@app.on_event("shutdown")
def _shutdown_services() -> None:
    """关闭常驻服务与子进程池。"""
    try:
        from alphaagent.compute import shutdown_global_worker_pool
        shutdown_global_worker_pool()
    except Exception as exc:  # noqa: BLE001
        main_logger.warning("算力工作池关闭异常: %s", exc)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/trading-defaults")
def trading_defaults() -> dict:
    """返回统一交易参数默认值，供前端初始化表单。"""
    from core.trading_config import defaults
    return defaults()


static_dir = Path(__file__).resolve().parent.parent / "static" / "dist"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
