"""
为整个工程提供统一的绝对路径
"""
import os.path


def get_project_path() -> str:
    """
    获取工程所在的根目录
    :return: 字符串根目录
    """
    # 1.当前文件夹的绝对路径
    current_path = os.path.abspath(__file__)
    # 2.当前文件夹的父级目录的绝对路径
    current_dir = os.path.dirname(current_path)
    # 3.获取工程的根目录
    project_path = os.path.dirname(current_dir)
    # 4.返回绝对路径函数调用方法
    return project_path


def get_abs_path(relative_path: str) -> str:
    """
    获取绝对路径
    :param relative_path: 传入相对路径
    :return: 得到绝对路径
    """
    # 1.获取工程根目录
    project_path = get_project_path()
    # 2.整合绝对路径
    return os.path.join(project_path, relative_path)

if __name__ == '__main__':
    print(get_abs_path("config/config.txt"))

