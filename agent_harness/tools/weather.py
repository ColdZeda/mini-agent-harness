"""weather：mock 天气查询。

固定数据，不联网。城市不在语料里时明确说没有，而不是编一个。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .base import ToolContext

_DATA: dict[str, dict[str, str]] = {
    "北京": {"condition": "晴", "temp": "18", "wind": "3 级"},
    "上海": {"condition": "多云", "temp": "21", "wind": "2 级"},
    "广州": {"condition": "阵雨", "temp": "26", "wind": "4 级"},
    "深圳": {"condition": "雷阵雨", "temp": "27", "wind": "5 级"},
    "厦门": {"condition": "晴", "temp": "24", "wind": "3 级"},
    "杭州": {"condition": "阴", "temp": "19", "wind": "2 级"},
    "成都": {"condition": "小雨", "temp": "17", "wind": "1 级"},
}


class WeatherParams(BaseModel):
    """weather 的参数。"""

    city: str = Field(..., description="城市名，例如 北京、广州", min_length=1, max_length=20)


def weather(city: str, *, ctx: ToolContext) -> str:
    """查询城市天气。"""
    key = city.strip().replace("市", "")
    data = _DATA.get(key)
    if data is None:
        available = "、".join(_DATA)
        return f"暂无「{city}」的天气数据。可查询城市：{available}"

    condition = data["condition"]
    temp = data["temp"]
    wind = data["wind"]
    return f"{key}：{condition}，气温 {temp}℃，风力 {wind}。（mock 数据，非实时）"


NAME = "weather"
DESCRIPTION = "查询指定城市的天气。问天气时用它，不要凭空回答。"
PARAMS = WeatherParams
