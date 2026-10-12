# -*- coding: utf-8 -*-
"""测试用：判断当前运行的是不是主仓（而不是 git worktree 或别处的副本）。

守卫把生产 / 数据层模块锚定在**本份代码**的包根目录（protocol._PKG_ROOT）上，按绝对路径比对调用方；
生产登记表 out/research/unseal_registry.json 也只存在于主仓（out/ 不进版本库）。
在 worktree 里跑测试时，这类“主仓环境事实”不成立，是守卫按设计工作，不是缺陷。"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def package_path(*parts):
    """本份代码里某个文件的绝对路径（与守卫计算包根的方式相同），用来模拟“调用方就是这个模块”。"""
    from vinf.research import protocol as P
    return os.path.join(P._PKG_ROOT, *parts).replace("\\", "/")


def is_main_checkout():
    """主仓：.git 是目录；git worktree 的 .git 是一个指向主仓的文件。"""
    return os.path.isdir(os.path.join(ROOT, ".git"))


NOT_MAIN_REASON = ("运行目录不是主仓（git worktree 或副本）：生产登记表 out/research/unseal_registry.json "
                   "只在主仓，守卫的生产路径也锚定在主仓；这是守卫按设计工作，此测试只在主仓执行")
