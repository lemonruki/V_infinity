"""Owned bridge / memory probe; synthetic allocation only, never real queue."""
import os, sys, time
import primitives71 as P
import owned_job71 as Owned
request = P.read(sys.argv[1])
value = Owned.verify_owned_parent(request, sys.executable)
value.update(actual_pid=os.getpid(), synthetic=True, global_queue_acquired=False)
P.save(sys.argv[2], value)
memory = bytearray(64 * 1024 ** 2)
for offset in range(0, len(memory), 4096): memory[offset] = 1
time.sleep(2)
