"""Windows venv redirector-aware OWNED Job identities and subtree counters."""
import ctypes, os, uuid
import primitives71 as P

class ProcessEntry(ctypes.Structure):
    _fields_ = [('dwSize', ctypes.c_ulong), ('cntUsage', ctypes.c_ulong), ('pid', ctypes.c_ulong),
        ('heap', ctypes.c_size_t), ('module', ctypes.c_ulong), ('threads', ctypes.c_ulong),
        ('parent', ctypes.c_ulong), ('priority', ctypes.c_long), ('flags', ctypes.c_ulong), ('exe', ctypes.c_wchar * 260)]

def kernel():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    definitions = {
        'CreateToolhelp32Snapshot': ([ctypes.c_ulong, ctypes.c_ulong], ctypes.c_void_p),
        'Process32FirstW': ([ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
        'Process32NextW': ([ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
        'OpenProcess': ([ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong], ctypes.c_void_p),
        'OpenJobObjectW': ([ctypes.c_ulong, ctypes.c_int, ctypes.c_wchar_p], ctypes.c_void_p),
        'IsProcessInJob': ([ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
        'QueryFullProcessImageNameW': ([ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)], ctypes.c_int),
        'CloseHandle': ([ctypes.c_void_p], ctypes.c_int)}
    for name, (args, result) in definitions.items():
        fn = getattr(k, name)
        fn.argtypes, fn.restype = args, result
    return k

def parent_map():
    k = kernel()
    handle = k.CreateToolhelp32Snapshot(2, 0)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        row = ProcessEntry()
        row.dwSize = ctypes.sizeof(row)
        out = {}
        ok = k.Process32FirstW(handle, ctypes.byref(row))
        while ok:
            out[int(row.pid)] = int(row.parent)
            ok = k.Process32NextW(handle, ctypes.byref(row))
        return out
    finally:
        k.CloseHandle(handle)

def named_job(J):
    """Same approved per-process/whole-job limits, with a private random Job name."""
    job = J.Job()
    old = job.handle
    k = job.k
    name = 'Local\\R71_' + uuid.uuid4().hex
    handle = k.CreateJobObjectW(None, name)
    if not handle:
        job.close()
        raise ctypes.WinError(ctypes.get_last_error())
    k.CloseHandle(old)
    job.handle = handle
    job.name = name
    limits = J.ExtendedLimit()
    limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x100 | 0x200
    limits.ProcessMemoryLimit = int(2.5 * P.GIB)
    limits.JobMemoryLimit = 4 * P.GIB
    if not k.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        error = ctypes.WinError(ctypes.get_last_error())
        job.close()
        raise error
    return job

def verify_owned_parent(request, interpreter):
    """Only direct parent or a verified one-hop SAME venv redirector is allowed."""
    k = kernel()
    job = k.OpenJobObjectW(4, False, request['job_name'])
    if not job:
        raise ValueError('identity:owned_named_Job_missing')
    mapping = parent_map()
    chain = [os.getpid()]
    current = os.getppid()
    if current != request['parent_pid']:
        if mapping.get(current) != request['parent_pid']:
            k.CloseHandle(job)
            raise ValueError('identity:not_direct_parent_or_one_venv_redirector')
        chain.append(current)
    handles = []
    try:
        for pid in chain:
            handle = k.OpenProcess(0x1000 | 0x400, False, pid)
            if not handle:
                raise ValueError('identity:own_process_query_failed')
            handles.append(handle)
            inside = ctypes.c_int()
            if not k.IsProcessInJob(handle, job, ctypes.byref(inside)) or not inside.value:
                raise ValueError('identity:process_outside_assigned_Job')
            if pid != os.getpid():
                buf, count = ctypes.create_unicode_buffer(32768), ctypes.c_ulong(32768)
                if not k.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(count)):
                    raise ValueError('identity:redirector_image_query_failed')
                if P.fp(buf.value)['sha256'] != P.fp(interpreter)['sha256']:
                    raise ValueError('identity:redirector_image_not_pinned_interpreter')
        return dict(parent=request['parent_pid'], owned_chain=chain, job_name=request['job_name'],
                    venv_redirector_verified=len(chain) == 2)
    finally:
        for handle in handles: k.CloseHandle(handle)
        k.CloseHandle(job)

def job_pids(job):
    buffer = ctypes.create_string_buffer(8 + 8 * 256)
    if not job.k.QueryInformationJobObject(job.handle, 3, buffer, ctypes.sizeof(buffer), None):
        raise ctypes.WinError(ctypes.get_last_error())
    count = ctypes.c_ulong.from_buffer(buffer, 4).value
    if count > 256:
        raise ValueError('identity:unexpected_owned_process_count')
    return list((ctypes.c_size_t * count).from_buffer(buffer, 8))

class TreeMonitor:
    def __init__(self, J, job, roots):
        self.J, self.job, self.roots = J, job, list(roots)
        self.k, self.handles = kernel(), {}
        self.peaks = [dict(peak_rss=0, peak_private_commit=0, observed_pids=[]) for _ in roots]
    def sample(self):
        pids = job_pids(self.job)
        mapping = parent_map()
        totals = [dict(rss=0, private_commit=0) for _ in self.roots]
        for pid in pids:
            if pid not in mapping and pid not in self.roots:
                continue  # exited between the two metadata snapshots
            ancestor, seen = pid, set()
            while ancestor not in self.roots and ancestor in mapping and ancestor not in seen:
                seen.add(ancestor)
                ancestor = mapping[ancestor]
            if ancestor not in self.roots:
                raise ValueError('identity:unassigned_descendant_in_owned_Job')
            index = self.roots.index(ancestor)
            if pid not in self.handles:
                handle = self.k.OpenProcess(0x400 | 0x10, False, pid)
                if not handle:
                    continue  # may exit between the Job snapshot and OpenProcess
                self.handles[pid] = handle
            value = self.J.process_memory(self.handles[pid])
            totals[index]['rss'] += max(value['rss'], value['peak_rss'])
            totals[index]['private_commit'] += max(value['private_commit'], value['peak_private_commit'])
            if pid not in self.peaks[index]['observed_pids']:
                self.peaks[index]['observed_pids'].append(pid)
        for index, value in enumerate(totals):
            self.peaks[index]['peak_rss'] = max(self.peaks[index]['peak_rss'], value['rss'])
            self.peaks[index]['peak_private_commit'] = max(self.peaks[index]['peak_private_commit'], value['private_commit'])
        return self.peaks
    def close(self):
        for handle in self.handles.values(): self.k.CloseHandle(handle)
        self.handles.clear()
