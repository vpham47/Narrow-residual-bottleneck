# Real-text examples: SQuAD, qwen_instruct_7b

valid 40; cut found 38; not found 2; of those, found once the 8 tokens after the span are allowed: 1

## IDENTIFIED: What is considered the centerpiece of the Jameel Gallery of Islamic Art?

gold `Ardabil Carpet` vs distractor `lacked tentacles`

> ...tury) to the early 20th century. The Jameel Gallery of Islamic Art, opened in 2006, houses a representative display of 400 objects with the highlight being the [[Ardabil Carpet]], the centrepiece of the gallery. The displays in this gallery cover objects from Spain, North Africa, the Middle East, Central Asia and Afghanistan. A masterpi...

answer-span tokens: [' Ard', 'abil', ' Carpet']; located cut: [' Ard']

greedy trajectory (min(restore, ablate) after each added position): 1.00

## IDENTIFIED: What station did the 20th anniversary special show before being shown on BBC?

gold `PBS` vs distractor `America`

> ...hannels other than BBC One. The 1983 20th anniversary special The Five Doctors had its début on 23 November (the actual date of the anniversary) on a number of [[PBS]] stations two days prior to its BBC One broadcast. The 1988 story Silver Nemesis was broadcast with all three episodes airing back to back on TVNZ in New Zealan...

answer-span tokens: [' PBS']; located cut: [' PBS']

greedy trajectory (min(restore, ablate) after each added position): 0.99

## IDENTIFIED: What was the Dutch leader's religious affiliation?

gold `Calvinist` vs distractor `highest on Earth`

> ... L'Oyseleur, lord of Villiers. Louise de Coligny, daughter of the murdered Huguenot leader Gaspard de Coligny, married William the Silent, leader of the Dutch ([[Calvinist]]) revolt against Spanish (Catholic) rule. As both spoke French in daily life, their court church in the Prinsenhof in Delft held services in French. The practic...

answer-span tokens: ['Cal', 'vin', 'ist']; located cut: ['vin', 'ist']

greedy trajectory (min(restore, ablate) after each added position): 0.02, 0.96

## IDENTIFIED: Who founded the Ming dynasty?

gold `Zhu Yuanzhang` vs distractor `specialised education and training`

> ...way. Toward the end, corruption and the persecution became so severe that Muslim generals joined Han Chinese in rebelling against the Mongols. The Ming founder [[Zhu Yuanzhang]] had Muslim generals like Lan Yu who rebelled against the Mongols and defeated them in combat. Some Muslim communities had a Chinese surname which meant "barrac...

answer-span tokens: [' Zhu', ' Yuan', 'z', 'hang']; located cut: [' Zhu']

greedy trajectory (min(restore, ablate) after each added position): 1.01

## NOT IDENTIFIED: Who created the nation's first aviation community?

gold `William Smilie` vs distractor `action-reaction pairs`

> ... the first aviation community to be built[citation needed] and there are now numerous such communities across the United States and around the world. Developer [[William Smilie]] created the nation's first planned aviation community. Still in operation today, the public use airport provides a unique neighborhood that spawned interest an...

answer-span tokens: [' William', ' Sm', 'il', 'ie']; located cut: none

greedy trajectory (min(restore, ablate) after each added position): 0.19, 0.55, 0.51, 0.45

extended pool (span + next 8 tokens): found=True, cut tokens [' William', ' created']

## NOT IDENTIFIED: Was the LM intended to return to Earth at all?

gold `Not` vs distractor `markets`

> ...unar Module (LM) was designed to descend from lunar orbit to land two astronauts on the Moon and take them back to orbit to rendezvous with the Command Module. [[Not]] designed to fly through the Earth's atmosphere or return to Earth, its fuselage was designed totally without aerodynamic considerations, and was of an extremel...

answer-span tokens: [' Not']; located cut: none

greedy trajectory (min(restore, ablate) after each added position): 0.10

extended pool (span + next 8 tokens): found=False, cut tokens []
