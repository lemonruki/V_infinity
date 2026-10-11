# -*- coding: utf-8 -*-
"""vinf.ops：确定性例行任务运行器（PLAN_ROLES_MIGRATION 第二节）。"""
from .runner import JobSpec, run_job, register_commands, EXIT_OK, EXIT_SKIP, EXIT_TIMEOUT, EXIT_ERROR
from .jobs import JOBS
