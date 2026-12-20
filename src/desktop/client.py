import httpx


class ApiError(Exception):
    pass


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs):
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            message = (
                f"Сервер {self.base_url} недоступен. Запустите сервис, см. README."
            )
            raise ApiError(message) from None
        except httpx.TimeoutException:
            raise ApiError(f"Сервер не ответил за {self.timeout:.0f} с") from None

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", "")
            except (ValueError, AttributeError):
                detail = response.text
            if isinstance(detail, list):
                detail = "неверные поля: " + ", ".join(
                    str(item["loc"][-1]) for item in detail
                )
            raise ApiError(f"Ошибка {response.status_code}: {detail}")

        return response.json()

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name: str):
        return self._request("GET", f"/groups/{name}/stats")

    def top_features(self, limit: int = 10):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload: dict):
        return self._request("POST", "/predict", json=payload)
