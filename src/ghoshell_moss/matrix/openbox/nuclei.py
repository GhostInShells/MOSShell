# Openbox nucleus manifest — canonical default mindflow perception nuclei.
#
# Shipped baseline: 10 NucleusMeta instances covering the full perception surface.
# Matrix scans via isinstance(obj, NucleusMeta) and registers each factory
# into the Mindflow runtime.
#
# Project extends by:  from ghoshell_moss.matrix.openbox.nuclei import *

from ghoshell_moss.core.mindflow import (
    AsideNucleusMeta,
    CellEventNucleusMeta,
    CommandNucleusMeta,
    InputNucleusMeta,
    InterruptNucleusMeta,
    KnockNucleusMeta,
    ListenerNucleusMeta,
    MindDeliveryNucleusMeta,
    NotifyNucleusMeta,
)
from ghoshell_moss.core.mindflow.inbox import InboxNucleusMeta
from ghoshell_moss.core.mindflow.scheduler import SchedulerNucleusMeta

__all__ = [
    'aside_nucleus',
    'cell_event_nucleus',
    'command_nucleus',
    'inbox_nucleus',
    'input_nucleus',
    'interrupt_nucleus',
    'knock_nucleus',
    'listener_nucleus',
    'mind_delivery_nucleus',
    'notify_nucleus',
    'scheduler_nucleus',
]

# input — user message (aggregate buffer, turn toward the user)
input_nucleus = InputNucleusMeta()

# notify — must-not-lose message (buffer on loss)
notify_nucleus = NotifyNucleusMeta()

# interrupt — stop now (take attention then drop)
interrupt_nucleus = InterruptNucleusMeta()

# command — execute logos directly
command_nucleus = CommandNucleusMeta()

# knock — losable attention request (dropped on loss)
knock_nucleus = KnockNucleusMeta()

# aside — notice without interrupting (buffer without attention)
aside_nucleus = AsideNucleusMeta()

# cell_event — cell lifecycle background hint
cell_event_nucleus = CellEventNucleusMeta()

listener_nucleus = ListenerNucleusMeta()

# mind_delivery — beside-path results buffered until the next turn
mind_delivery_nucleus = MindDeliveryNucleusMeta()

# scheduler — the ghost's own time plan; a due instant becomes an aside/knock/notify/interrupt signal
scheduler_nucleus = SchedulerNucleusMeta()

# inbox — the ghost's mailbox; a delivery is stored, then governed by its group's tier
inbox_nucleus = InboxNucleusMeta()
