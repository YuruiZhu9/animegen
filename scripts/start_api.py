#!/usr/bin/env python3
"""AnimeGen 统一 API 服务启动脚本"""

import sys
import signal
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    import uvicorn
    from api.core.config import get_config

    cfg = get_config()
    host = cfg.api.host
    port = cfg.api.port

    print(f"启动 AnimeGen API 服务: http://{host}:{port}")
    print(f"API 文档: http://{host}:{port}/docs")

    def signal_handler(sig, frame):
        print("\n正在停止 API 服务...")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=cfg.api.debug,
        log_level="info",
    )


if __name__ == "__main__":
    main()
