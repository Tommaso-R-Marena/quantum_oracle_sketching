/-
Copyright 2026 Tommaso R. Marena
SPDX-License-Identifier: Apache-2.0
-/
import QOS

/-! Print the axioms behind each main theorem. Only Lean's three standard ones may appear. -/

#print axioms QOS.Protocol.output_apply
#print axioms QOS.Protocol.error_ge
#print axioms QOS.Protocol.rate_ge
#print axioms QOS.symmetricSketch_output
#print axioms QOS.oracle_eq_of_sketch
#print axioms QOS.exists_protocol
#print axioms QOS.runQueries_mixture
#print axioms QOS.sketch_algorithm
#print axioms QOS.windows_le
#print axioms QOS.exists_protocol_sharp
#print axioms QOS.realSketch_output
#print axioms QOS.realSketch_error
#print axioms QOS.Protocol.phase_signal_le
#print axioms QOS.meanRun_bound
#print axioms QOS.memory_bound
