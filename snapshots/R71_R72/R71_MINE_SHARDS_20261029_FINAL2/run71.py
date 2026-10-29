import sys, traceback
from datetime import datetime
import runtime71 as R
import primitives71 as P

if __name__ == '__main__':
    try:
        action = sys.argv[1] if len(sys.argv) > 1 else ''
        if action == 'child' and len(sys.argv) == 4:
            code = R.child(sys.argv[2], sys.argv[3])
        elif action == 'verify':
            code = R.cold_verify()
        elif action == 'install':
            code = R.install()
        elif action == 'disable':
            code = R.install(disable=True)
        elif action in ('pilot_mine', 'pilot_portrait'):
            code = R.pilot(action.split('_')[1])
        elif action in ('mine', 'pass1', 'pass2'):
            code = R.stage_run(action)
        elif action == 'tables':
            code = R.build_table()
        elif action == 'tables_B':
            code = R.build_table('B')
        else:
            raise ValueError('fixed_R71_entry_required')
        raise SystemExit(code)
    except Exception as error:
        raw = traceback.format_exc()
        folder = R.HERE / 'rejections' / datetime.now(R.BJ).strftime('%Y%m%dT%H%M%S_%f')
        paused = type(error).__name__ == 'WindowEnd'
        P.save(folder / ('pause.json' if paused else 'failure.json'), dict(type=type(error).__name__, message=str(error), traceback=raw,
            entry=sys.argv[1:]))
        if paused:
            print('window_pause_resume_same_entry:' + str(folder))
            raise SystemExit(20)
        wait = isinstance(error, FileExistsError) and 'queue.run.lock' in str(error)
        wait = wait or 'available_memory_below_' in str(error) or 'blackout_wait' in str(error)
        if wait:
            print('admission_wait:' + str(error))
            raise SystemExit(2)
        traceback.print_exc()
        raise SystemExit(4)
