import os
import csv
from datetime import datetime
from utils.logger_handler import logger
from langchain_core.tools import tool
from rags.rag_service import RagSummarizeService
import random
from utils.config_handler import agent_conf
from utils.path_tool import get_abs_path

_rag_instance = None

# 模块级缓存：模拟用户信息，首次随机后保持稳定
_cached_user_id = None
_cached_location = None


def _get_rag():
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RagSummarizeService()
    return _rag_instance

user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010"]

# 多套模拟天气数据，按城市返回不同结果
_weather_data = {
    "深圳": "城市深圳天气为多云，气温28摄氏度，空气湿度65%，东南风2级，AQI 35，未来3小时无降雨",
    "合肥": "城市合肥天气为晴转多云，气温22摄氏度，空气湿度55%，北风1级，AQI 52，傍晚可能有小雨",
    "杭州": "城市杭州天气为小雨，气温18摄氏度，空气湿度80%，东北风3级，AQI 28，持续小雨至夜间",
    "北京": "城市北京天气为晴，气温15摄氏度，空气湿度30%，西北风4级，AQI 60，昼夜温差大",
    "上海": "城市上海天气为阴，气温20摄氏度，空气湿度70%，东风2级，AQI 45，局部地区有雾",
    "成都": "城市成都天气为阴转小雨，气温16摄氏度，空气湿度75%，北风1级，AQI 55，体感湿冷",
}

external_data = {}


@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    return _get_rag().rag_summarize_cached(query)


@tool(description="获取指定城市的天气，以消息字符串的形式返回")
def get_weather(city: str) -> str:
    if city in _weather_data:
        return _weather_data[city]
    # 未收录的城市，返回通用模拟数据
    return f"城市{city}天气为晴天，气温24摄氏度，空气湿度50%，南风1级，AQI 40，近期无极端天气"


@tool(description="获取用户所在城市的名称，以纯字符串形式返回")
def get_user_location() -> str:
    global _cached_location
    if _cached_location is None:
        _cached_location = random.choice(list(_weather_data.keys()))
    return _cached_location


@tool(description="获取用户的ID，以纯字符串形式返回")
def get_user_id() -> str:
    global _cached_user_id
    if _cached_user_id is None:
        _cached_user_id = random.choice(user_ids)
    return _cached_user_id


@tool(description="获取当前月份，以纯字符串形式返回")
def get_current_month() -> str:
    return datetime.now().strftime("%Y-%m")


def generate_external_data():
    """
    {
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
        "user_id": {
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            "month" : {"特征": xxx, "效率": xxx, ...}
            ...
        },
        ...
    }
    :return:
    """
    if not external_data:
        external_data_path = get_abs_path(agent_conf["external_data_path"])

        if not os.path.exists(external_data_path):
            raise FileNotFoundError(f"外部数据文件{external_data_path}不存在")

        with open(external_data_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                user_id = row.get("用户ID", "").strip()
                feature = row.get("特征", "").strip()
                efficiency = row.get("清洁效率", "").strip()
                consumables = row.get("耗材", "").strip()
                comparison = row.get("对比", "").strip()
                time = row.get("时间", "").strip()

                if user_id not in external_data:
                    external_data[user_id] = {}

                external_data[user_id][time] = {
                    "特征": feature,
                    "效率": efficiency,
                    "耗材": consumables,
                    "对比": comparison,
                }


@tool(description="从外部系统中获取指定用户在指定月份的使用记录，以纯字符串形式返回， 如果未检索到返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    generate_external_data()

    try:
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[fetch_external_data]未能检索到用户：{user_id}在{month}的使用记录数据")
        return ""


@tool(description="无入参，无返回值，调用后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"
