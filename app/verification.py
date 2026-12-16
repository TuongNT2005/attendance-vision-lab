from collections import OrderedDict
from threading import Lock
from time import monotonic

class VerificationGate:
    """Three distinct consecutive frames, bounded state. This is NOT liveness."""
    def __init__(self,required=3,ttl=30,max_sessions=500):
        self.required=required;self.ttl=ttl;self.max_sessions=max_sessions;self.sessions=OrderedDict();self.lock=Lock()
    def observe(self,session,person,digest,now=None):
        now=monotonic() if now is None else now
        with self.lock:
            for key in list(self.sessions):
                if now-self.sessions[key]['time']>self.ttl:del self.sessions[key]
            previous=self.sessions.pop(session,None)
            if not person:return False,0
            if previous and previous['person']==person:
                seen=previous['seen']
                if digest not in seen:seen.add(digest)
            else:seen={digest}
            self.sessions[session]={'person':person,'seen':seen,'time':now}
            while len(self.sessions)>self.max_sessions:self.sessions.popitem(last=False)
            count=len(seen)
            if count>=self.required:
                del self.sessions[session]
                return True,count
            return False,count
