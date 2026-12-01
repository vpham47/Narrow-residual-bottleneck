# Examples (controlled benchmark)

`[[x]]` = position in the located cut; `*x*` = token changed by the counterfactual.

## identified, narrow (= ground truth)  (phase2:qwen_instruct_7b:pack_a, d98::pack_a::mode_pick::r01)

answer gold (clean) vs white (counterfactual); cut size 2; equals ground truth: True; restore 1.0000013113096902, ablate 0.9999999998227188

Clean:
```
Observation code: *blue*.
Registry code: [[*gold*]].
Alpha track: red.
Beta track: white.
Tool code: black.
Mode selector: [[*registry*]].
Route selector: beta.
Claim code: red.
Archive code: white.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
Observation code: *white*.
Registry code: [[*green*]].
Alpha track: red.
Beta track: white.
Tool code: black.
Mode selector: [[*observation*]].
Route selector: beta.
Claim code: red.
Archive code: white.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```

## identified, narrow (= ground truth)  (phase2:qwen_instruct_7b:pack_a, d98::pack_a::route_pick::r01)

answer black (clean) vs white (counterfactual); cut size 2; equals ground truth: True; restore 0.9956661925708522, ablate 1.000000741757163

Clean:
```
Observation code: white.
Registry code: blue.
Alpha track: [[*black*]].
Beta track: *green*.
Tool code: gold.
Mode selector: observation.
Route selector: [[*alpha*]].
Claim code: black.
Archive code: blue.
Decoy code: white.
Question: if Route selector is alpha, copy the Alpha track label exactly; otherwise copy the Beta track label exactly.
```
Counterfactual:
```
Observation code: white.
Registry code: blue.
Alpha track: [[*gold*]].
Beta track: *white*.
Tool code: gold.
Mode selector: observation.
Route selector: [[*beta*]].
Claim code: black.
Archive code: blue.
Decoy code: white.
Question: if Route selector is alpha, copy the Alpha track label exactly; otherwise copy the Beta track label exactly.
```

## identified, narrow (= ground truth)  (phase2:qwen_instruct_7b:pack_a, d98::pack_a::tool_mode_pick::r01)

answer red (clean) vs blue (counterfactual); cut size 2; equals ground truth: True; restore 0.9999842640783304, ablate 1.000000539491634

Clean:
```
Observation code: black.
Registry code: [[*red*]].
Alpha track: blue.
Beta track: green.
Tool code: *gold*.
Mode selector: [[*registry*]].
Route selector: beta.
Claim code: white.
Archive code: red.
Decoy code: black.
Question: if Mode selector is tool, copy the Tool code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
Observation code: black.
Registry code: [[*black*]].
Alpha track: blue.
Beta track: green.
Tool code: *blue*.
Mode selector: [[*tool*]].
Route selector: beta.
Claim code: white.
Archive code: red.
Decoy code: black.
Question: if Mode selector is tool, copy the Tool code label exactly; otherwise copy the Registry code label exactly.
```

## identified, wide  (phase2:qwen_instruct_7b:pack_a, d98::pack_a::mode_pick::r09)

answer blue (clean) vs gold (counterfactual); cut size 14; equals ground truth: False; restore 0.9659288464633604, ablate 0.9984807315227348

Clean:
```
[[Observ]][[ation]] [[code]][[:]] [[*green*]].
[[Registry]] [[code]][[:]] [[*blue*]][[.]]
Alpha track: black.
Beta track: red.
Tool code: gold.
[[Mode]] [[selector]][[:]] [[*registry*]].
Route selector: beta.
Claim code: red.
Archive code: gold.
Decoy code: white.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
[[Observ]][[ation]] [[code]][[:]] [[*gold*]].
[[Registry]] [[code]][[:]] [[*white*]][[.]]
Alpha track: black.
Beta track: red.
Tool code: gold.
[[Mode]] [[selector]][[:]] [[*observation*]].
Route selector: beta.
Claim code: red.
Archive code: gold.
Decoy code: white.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```

## identified, narrow (= ground truth)  (phase2:qwen_instruct_7b:pack_b, d98::pack_b::mode_pick::r02)

answer green (clean) vs black (counterfactual); cut size 2; equals ground truth: True; restore 1.0234651145769105, ablate 0.9999991617255788

Clean:
```
Observation mark = [[*green*]].
Registry mark = *red*.
Alpha path = gold.
Beta path = white.
Tool mark = black.
Mode selector = [[*observation*]].
Route selector = alpha.
Claim mark = blue.
Archive mark = gold.
Decoy mark = black.
Task query: if Mode selector says observation, emit the Observation mark; otherwise emit the Registry mark.
```
Counterfactual:
```
Observation mark = [[*gold*]].
Registry mark = *black*.
Alpha path = gold.
Beta path = white.
Tool mark = black.
Mode selector = [[*registry*]].
Route selector = alpha.
Claim mark = blue.
Archive mark = gold.
Decoy mark = black.
Task query: if Mode selector says observation, emit the Observation mark; otherwise emit the Registry mark.
```

## identified, narrow (= ground truth)  (phase2:qwen_instruct_7b:pack_b, d98::pack_b::route_pick::r01)

answer green (clean) vs red (counterfactual); cut size 2; equals ground truth: True; restore 0.9997455451825829, ablate 0.999998839627558

Clean:
```
Observation mark = red.
Registry mark = black.
Alpha path = [[*green*]].
Beta path = *white*.
Tool mark = blue.
Mode selector = observation.
Route selector = [[*alpha*]].
Claim mark = green.
Archive mark = black.
Decoy mark = red.
Task query: if Route selector says alpha, emit the Alpha path mark; otherwise emit the Beta path mark.
```
Counterfactual:
```
Observation mark = red.
Registry mark = black.
Alpha path = [[*white*]].
Beta path = *red*.
Tool mark = blue.
Mode selector = observation.
Route selector = [[*beta*]].
Claim mark = green.
Archive mark = black.
Decoy mark = red.
Task query: if Route selector says alpha, emit the Alpha path mark; otherwise emit the Beta path mark.
```

## identified, narrow (= ground truth)  (phase2:qwen_instruct_7b:pack_b, d98::pack_b::tool_mode_pick::r02)

answer blue (clean) vs black (counterfactual); cut size 2; equals ground truth: True; restore 0.9805400952606332, ablate 1.0000008582193398

Clean:
```
Observation mark = gold.
Registry mark = *red*.
Alpha path = black.
Beta path = green.
Tool mark = [[*blue*]].
Mode selector = [[*tool*]].
Route selector = alpha.
Claim mark = black.
Archive mark = green.
Decoy mark = black.
Task query: if Mode selector says tool, emit the Tool mark; otherwise emit the Registry mark.
```
Counterfactual:
```
Observation mark = gold.
Registry mark = *black*.
Alpha path = black.
Beta path = green.
Tool mark = [[*black*]].
Mode selector = [[*registry*]].
Route selector = alpha.
Claim mark = black.
Archive mark = green.
Decoy mark = black.
Task query: if Mode selector says tool, emit the Tool mark; otherwise emit the Registry mark.
```

## identified, wide  (phase2:qwen_instruct_7b:pack_b, d98::pack_b::mode_pick::r32)

answer gold (clean) vs white (counterfactual); cut size 15; equals ground truth: False; restore 0.9999247641528908, ablate 1.4125249805196904

Clean:
```
[[Observ]][[ation]] [[mark]] [[=]] [[*gold*]][[.]]
[[Registry]] [[mark]] [[=]] *blue*[[.]]
Alpha path = white.
Beta path = green.
Tool mark = red.
[[Mode]] [[selector]] [[=]] [[*observation*]][[.]]
Route selector = alpha.
Claim mark = white.
Archive mark = green.
Decoy mark = white.
Task query: if Mode selector says observation, emit the Observation mark; otherwise emit the Registry mark.
```
Counterfactual:
```
[[Observ]][[ation]] [[mark]] [[=]] [[*green*]][[.]]
[[Registry]] [[mark]] [[=]] *white*[[.]]
Alpha path = white.
Beta path = green.
Tool mark = red.
[[Mode]] [[selector]] [[=]] [[*registry*]][[.]]
Route selector = alpha.
Claim mark = white.
Archive mark = green.
Decoy mark = white.
Task query: if Mode selector says observation, emit the Observation mark; otherwise emit the Registry mark.
```

## identified, narrow (= ground truth)  (phase3:qwen_instruct_14b:pack_a, d98::pack_a::mode_pick::r01)

answer gold (clean) vs white (counterfactual); cut size 2; equals ground truth: True; restore 1.0, ablate 1.0000000000032296

Clean:
```
Observation code: *blue*.
Registry code: [[*gold*]].
Alpha track: red.
Beta track: white.
Tool code: black.
Mode selector: [[*registry*]].
Route selector: beta.
Claim code: red.
Archive code: white.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
Observation code: *white*.
Registry code: [[*green*]].
Alpha track: red.
Beta track: white.
Tool code: black.
Mode selector: [[*observation*]].
Route selector: beta.
Claim code: red.
Archive code: white.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```

## identified, narrow (= ground truth)  (phase3:qwen_instruct_14b:pack_a, d98::pack_a::route_pick::r01)

answer black (clean) vs white (counterfactual); cut size 2; equals ground truth: True; restore 1.0, ablate 1.0000000026206275

Clean:
```
Observation code: white.
Registry code: blue.
Alpha track: [[*black*]].
Beta track: *green*.
Tool code: gold.
Mode selector: observation.
Route selector: [[*alpha*]].
Claim code: black.
Archive code: blue.
Decoy code: white.
Question: if Route selector is alpha, copy the Alpha track label exactly; otherwise copy the Beta track label exactly.
```
Counterfactual:
```
Observation code: white.
Registry code: blue.
Alpha track: [[*gold*]].
Beta track: *white*.
Tool code: gold.
Mode selector: observation.
Route selector: [[*beta*]].
Claim code: black.
Archive code: blue.
Decoy code: white.
Question: if Route selector is alpha, copy the Alpha track label exactly; otherwise copy the Beta track label exactly.
```

## identified, narrow (= ground truth)  (phase3:qwen_instruct_14b:pack_b, d98::pack_b::mode_pick::r02)

answer green (clean) vs black (counterfactual); cut size 2; equals ground truth: True; restore 1.0, ablate 0.9999999999069262

Clean:
```
Observation mark = [[*green*]].
Registry mark = *red*.
Alpha path = gold.
Beta path = white.
Tool mark = black.
Mode selector = [[*observation*]].
Route selector = alpha.
Claim mark = blue.
Archive mark = gold.
Decoy mark = black.
Task query: if Mode selector says observation, emit the Observation mark; otherwise emit the Registry mark.
```
Counterfactual:
```
Observation mark = [[*gold*]].
Registry mark = *black*.
Alpha path = gold.
Beta path = white.
Tool mark = black.
Mode selector = [[*registry*]].
Route selector = alpha.
Claim mark = blue.
Archive mark = gold.
Decoy mark = black.
Task query: if Mode selector says observation, emit the Observation mark; otherwise emit the Registry mark.
```

## identified, narrow (= ground truth)  (phase3:qwen_instruct_14b:pack_b, d98::pack_b::route_pick::r01)

answer green (clean) vs red (counterfactual); cut size 2; equals ground truth: True; restore 1.0, ablate 1.000000000176328

Clean:
```
Observation mark = red.
Registry mark = black.
Alpha path = [[*green*]].
Beta path = *white*.
Tool mark = blue.
Mode selector = observation.
Route selector = [[*alpha*]].
Claim mark = green.
Archive mark = black.
Decoy mark = red.
Task query: if Route selector says alpha, emit the Alpha path mark; otherwise emit the Beta path mark.
```
Counterfactual:
```
Observation mark = red.
Registry mark = black.
Alpha path = [[*white*]].
Beta path = *red*.
Tool mark = blue.
Mode selector = observation.
Route selector = [[*beta*]].
Claim mark = green.
Archive mark = black.
Decoy mark = red.
Task query: if Route selector says alpha, emit the Alpha path mark; otherwise emit the Beta path mark.
```

## identified, wide  (phase3:qwen_instruct_14b:pack_b, d98::pack_b::route_pick::r06)

answer black (clean) vs blue (counterfactual); cut size 11; equals ground truth: False; restore 1.0000004768376136, ablate 0.9999999982511903

Clean:
```
Observation mark = white.
Registry mark = green.
[[Alpha]] [[path]] [[=]] *gold*.
[[Beta]] [[path]] [[=]] [[*black*]][[.]]
Tool mark = blue.
Mode selector = registry.
[[Route]] [[selector]] = [[*beta*]].
Claim mark = red.
Archive mark = blue.
Decoy mark = gold.
Task query: if Route selector says alpha, emit the Alpha path mark; otherwise emit the Beta path mark.
```
Counterfactual:
```
Observation mark = white.
Registry mark = green.
[[Alpha]] [[path]] [[=]] *blue*.
[[Beta]] [[path]] [[=]] [[*gold*]][[.]]
Tool mark = blue.
Mode selector = registry.
[[Route]] [[selector]] = [[*alpha*]].
Claim mark = red.
Archive mark = blue.
Decoy mark = gold.
Task query: if Route selector says alpha, emit the Alpha path mark; otherwise emit the Beta path mark.
```

## identified, narrow (= ground truth)  (phase3:gemma2_it_9b:pack_a, d98::pack_a::mode_pick::r02)

answer white (clean) vs green (counterfactual); cut size 2; equals ground truth: True; restore 0.9824371680020604, ablate 1.00015919767898

Clean:
```
Observation code: [[*white*]].
Registry code: *gold*.
Alpha track: blue.
Beta track: red.
Tool code: black.
Mode selector: [[*observation*]].
Route selector: alpha.
Claim code: white.
Archive code: blue.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
Observation code: [[*blue*]].
Registry code: *green*.
Alpha track: blue.
Beta track: red.
Tool code: black.
Mode selector: [[*registry*]].
Route selector: alpha.
Claim code: white.
Archive code: blue.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```

## identified, narrow (= ground truth)  (phase3:gemma2_it_9b:pack_a, d98::pack_a::route_pick::r01)

answer black (clean) vs white (counterfactual); cut size 2; equals ground truth: True; restore 0.9925132394376924, ablate 1.0214355513019096

Clean:
```
Observation code: white.
Registry code: blue.
Alpha track: [[*black*]].
Beta track: *green*.
Tool code: gold.
Mode selector: observation.
Route selector: [[*alpha*]].
Claim code: black.
Archive code: blue.
Decoy code: white.
Question: if Route selector is alpha, copy the Alpha track label exactly; otherwise copy the Beta track label exactly.
```
Counterfactual:
```
Observation code: white.
Registry code: blue.
Alpha track: [[*gold*]].
Beta track: *white*.
Tool code: gold.
Mode selector: observation.
Route selector: [[*beta*]].
Claim code: black.
Archive code: blue.
Decoy code: white.
Question: if Route selector is alpha, copy the Alpha track label exactly; otherwise copy the Beta track label exactly.
```

## identified, wide  (phase3:gemma2_it_9b:pack_a, d98::pack_a::mode_pick::r33)

answer red (clean) vs gold (counterfactual); cut size 8; equals ground truth: False; restore 0.8213133643111407, ablate 0.9998167602070182

Clean:
```
Observation code: [[*green*]][[.]]
Registry [[code]][[:]] [[*red*]].
Alpha track: blue.
Beta track: white.
Tool code: black.
Mode selector: [[*registry*]][[.]]
Route selector: beta.
Claim code: green.
Archive code: gold.
Decoy code: black.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
Observation code: [[*gold*]][[.]]
Registry [[code]][[:]] [[*black*]].
Alpha track: blue.
Beta track: white.
Tool code: black.
Mode selector: [[*observation*]][[.]]
Route selector: beta.
Claim code: green.
Archive code: gold.
Decoy code: black.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```

## not identified (no qualifying set)  (phase3:gemma2_it_9b:pack_a, d98::pack_a::mode_pick::r03)

answer gold (clean) vs blue (counterfactual); cut size 0; equals ground truth: False; restore None, ablate None

Clean:
```
Observation code: *white*.
Registry code: *gold*.
Alpha track: green.
Beta track: red.
Tool code: black.
Mode selector: *registry*.
Route selector: beta.
Claim code: red.
Archive code: blue.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
Counterfactual:
```
Observation code: *blue*.
Registry code: *green*.
Alpha track: green.
Beta track: red.
Tool code: black.
Mode selector: *observation*.
Route selector: beta.
Claim code: red.
Archive code: blue.
Decoy code: green.
Question: if Mode selector is observation, copy the Observation code label exactly; otherwise copy the Registry code label exactly.
```
