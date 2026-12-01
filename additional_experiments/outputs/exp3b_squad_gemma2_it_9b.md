# Real-text examples: SQuAD, gemma2_it_9b

valid 40; cut found 21; not found 19; of those, found once the 8 tokens after the span are allowed: 5

## IDENTIFIED: Who painted the retable of St. George that is in the V&A collection?

gold `Andrés Marzal De Sax` vs distractor `to guard against armed groups`

> ...the largest objects in the collection is the Spanish tempera on wood, 670 x 486 cm, retable of St George, c. 1400, consisting of numerous scenes and painted by [[Andrés Marzal De Sax]] in Valencia.

answer-span tokens: [' Andrés', ' Mar', 'zal', ' De', ' Sax']; located cut: [' Andrés']

greedy trajectory (min(restore, ablate) after each added position): 1.00

## IDENTIFIED: What player punched the ball in from the 2?

gold `Anderson` vs distractor `Turkey`

> ...while, Denver's offense was kept out of the end zone for three plays, but a holding penalty on cornerback Josh Norman gave the Broncos a new set of downs. Then [[Anderson]] scored on a 2-yard touchdown run and Manning completed a pass to Bennie Fowler for a 2-point conversion, giving Denver a 24–10 lead with 3:08 left and essentia...

answer-span tokens: [' Anderson']; located cut: [' Anderson']

greedy trajectory (min(restore, ablate) after each added position): 1.00

## IDENTIFIED: Who was the inventor of the atmospheric engine?

gold `Thomas Newcomen` vs distractor `Capital Cities Communications`

> The first commercially successful true engine, in that it could generate power and transmit it to a machine, was the atmospheric engine, invented by [[Thomas Newcomen]] around 1712. It was an improvement over Savery's steam pump, using a piston as proposed by Papin. Newcomen's engine was relatively inefficient, and in most cas...

answer-span tokens: [' Thomas', ' New', 'comen']; located cut: [' Thomas', 'comen']

greedy trajectory (min(restore, ablate) after each added position): 0.64, 0.85

## IDENTIFIED: Where did Genghis Khan spend the summer after taking Deshun?

gold `Liupanshan` vs distractor `Arthur H. Compton`

> ...s against the invaders outside the city gate. Ma Jianlong later died from wounds received from arrows in battle. Genghis Khan, after conquering Deshun, went to [[Liupanshan]] (Qingshui County, Gansu Province) to escape the severe summer. The new Tangut emperor quickly surrendered to the Mongols, and the rest of the Tanguts officiall...

answer-span tokens: [' Li', 'up', 'ans', 'han']; located cut: [' Li']

greedy trajectory (min(restore, ablate) after each added position): 1.00

## NOT IDENTIFIED: What station did the 20th anniversary special show before being shown on BBC?

gold `PBS` vs distractor `Viking`

> ...hannels other than BBC One. The 1983 20th anniversary special The Five Doctors had its début on 23 November (the actual date of the anniversary) on a number of [[PBS]] stations two days prior to its BBC One broadcast. The 1988 story Silver Nemesis was broadcast with all three episodes airing back to back on TVNZ in New Zealan...

answer-span tokens: [' PBS']; located cut: none

greedy trajectory (min(restore, ablate) after each added position): 0.69

extended pool (span + next 8 tokens): found=True, cut tokens [' PBS', ' stations']

## NOT IDENTIFIED: What was the given name of Miami's stadium at the time of Super Bowl 50?

gold `Sun Life Stadium` vs distractor `rats and fleas`

> The league eventually narrowed the bids to three sites: New Orleans' Mercedes-Benz Superdome, Miami's [[Sun Life Stadium]], and the San Francisco Bay Area's Levi's Stadium.

answer-span tokens: [' Sun', ' Life', ' Stadium']; located cut: none

greedy trajectory (min(restore, ablate) after each added position): 0.22, 0.58, 0.77

extended pool (span + next 8 tokens): found=False, cut tokens []

## NOT IDENTIFIED: What country is this teaching subject discussing?

gold `United States` vs distractor `holy priesthood`

> This is true throughout most of the [[United States]] as well. However, alternative approaches for primary education do exist. One of these, sometimes referred to as a "platoon" system, involves placing a group of...

answer-span tokens: [' United', ' States']; located cut: none

greedy trajectory (min(restore, ablate) after each added position): 0.00, 0.02

extended pool (span + next 8 tokens): found=False, cut tokens []

## NOT IDENTIFIED: Prior to Super Bowl 50, when were the Broncos last there?

gold `Super Bowl XLVIII` vs distractor `German-language publications`

> ...s became one of four teams to have made eight appearances in the Super Bowl. The Broncos made their second Super Bowl appearance in three years, having reached [[Super Bowl XLVIII]], while the Panthers made their second Super Bowl appearance in franchise history, their other appearance being Super Bowl XXXVIII. Coincidentally, both teams w...

answer-span tokens: [' Super', ' Bowl', ' XLV', 'III']; located cut: none

greedy trajectory (min(restore, ablate) after each added position): 0.20, 0.46, 0.57, 0.66

extended pool (span + next 8 tokens): found=False, cut tokens []
