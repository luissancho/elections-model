"""
Methodology types of the pollsters (``mtype`` of the catalogue) that stay out of the model, enter it with a reduced
weight or stay out of the studies.

It imports nothing, so the model and the web layer share it without loading each other.
"""

# Aggregators (averages of other polls) and open online panels: their polls never enter the average, they get no
# rating and they are left out of the public rankings and listings; their errors and their means are still measured
DROP_MTYPES = ('aggr', 'online')

# Types whose polls enter the average with their weight multiplied by a factor (`weight_mtype`, see
# `Forecaster.build_series`); their pollsters are rated and listed like any other. None today. Automated calls
# (`ivr`: a recording asks the questions, without an interviewer) were dropped from 2026-11-12 to 2026-11-30 and
# had a factor of 0.13 that day, never deployed, fixed so that the last poll of the tracking of SW Demoscopia
# (13,000 interviews piled up in 29 days) weighed what the last poll of the CIS did in the average of 2026-11-23.
# Since method 20 the closeness of a poll is measured over the days of its fieldwork, which is what that factor
# was making up for, and the method of the house counts in its prior quality and so in its rating: the factor
# went on 2026-12-01 (decision of Luis) and those polls enter the average like any other
MTYPE_WEIGHTS = {}

# Types the studies of the published elections leave out (`studies.herd`, `studies.shy`): they were registered without
# aggregators, open online panels nor automated calls, and their pages say so, whatever the average does with them
STUDY_DROP_MTYPES = DROP_MTYPES + ('ivr',)
