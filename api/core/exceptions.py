"""AnimeGen 自定义异常"""


class AnimeGenException(Exception):
    def __init__(self, message: str, code: str = "UNKNOWN_ERROR"):
        self.message = message
        self.code = code
        super().__init__(message)


class ServiceUnavailableError(AnimeGenException):
    def __init__(self, service: str, detail: str = ""):
        msg = f"{service} 服务不可用"
        if detail:
            msg += f": {detail}"
        super().__init__(msg, code="SERVICE_UNAVAILABLE")
        self.service = service


class ModelNotFoundError(AnimeGenException):
    def __init__(self, model_name: str):
        super().__init__(f"模型未找到: {model_name}", code="MODEL_NOT_FOUND")
        self.model_name = model_name


class VRAMExceededError(AnimeGenException):
    def __init__(self, required_mb: float, available_mb: float):
        super().__init__(
            f"显存不足: 需要 {required_mb:.0f}MB, 可用 {available_mb:.0f}MB",
            code="VRAM_EXCEEDED",
        )
        self.required_mb = required_mb
        self.available_mb = available_mb


class InvalidParameterError(AnimeGenException):
    def __init__(self, parameter: str, reason: str = ""):
        msg = f"参数无效: {parameter}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg, code="INVALID_PARAMETER")


class GenerationError(AnimeGenException):
    def __init__(self, detail: str):
        super().__init__(f"生成失败: {detail}", code="GENERATION_ERROR")
