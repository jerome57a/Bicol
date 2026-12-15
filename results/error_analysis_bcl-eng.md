# Error analysis - bcl-eng (33 mistranslated test sentences, fine-tuned model)

Category source: `category` (rule-based first pass - review by hand!)

## Count per category (report 5.3)

| Category | Count | Share |
|---|---|---|
| Other (lexical / meaning) | 30 | 91% |
| Morphological / Prefix | 3 | 9% |

## Table A1 - complete error analysis log (Appendix A)

| No. | Source sentence | Reference translation | System output | Error category | Note |
|---|---|---|---|---|---|
| 1 | Marhay man ako. | I'm fine. | I'm happy. | Other (lexical / meaning) | wrong word: 'happy' instead of 'fine'; source word(s) unseen in training: man |
| 2 | Ikan misa ngunyan na aga. | There is Mass this morning. | It's breakfast morning. | Other (lexical / meaning) | wrong word: 'it's breakfast' instead of 'there is mass this'; source word(s) unseen in training: misa |
| 3 | Ikan sugok si Tatay. | Dad has eggs. | Dad has food. | Other (lexical / meaning) | wrong word: 'food' instead of 'eggs' |
| 4 | Mahali kita aban aban. | Let's leave later. | Let's eat later. | Other (lexical / meaning) | wrong word: 'eat' instead of 'leave' |
| 5 | Ikan akong sarong bangka. | I have one boat. | I have a boat. | Other (lexical / meaning) | wrong word: 'a' instead of 'one' |
| 6 | Mamila ining bado? | How much are these clothes? | How much is this clothes? | Other (lexical / meaning) | wrong word: 'is this' instead of 'are these' |
| 7 | Masiram an tubig. | The water is delicious. | The water is nice. | Other (lexical / meaning) | wrong word: 'nice' instead of 'delicious' |
| 8 | Masiram an mangga digdi. | The mangoes here are delicious. | The mango here is delicious. | Morphological / Prefix | 'mango' instead of 'mangoes' |
| 9 | Maogma ako na makita ka. | I'm glad to see you. | I'm happy to see you. | Other (lexical / meaning) | wrong word: 'happy' instead of 'glad'; source word(s) unseen in training: makita |
| 10 | Ikan kamo sugok? | Do you have eggs? | Do you have food? | Other (lexical / meaning) | wrong word: 'food' instead of 'eggs' |
| 11 | Ini an bado ni Ana. | These are Ana's clothes. | This is Ana's clothes. | Other (lexical / meaning) | wrong word: 'this is' instead of 'these are' |
| 12 | Ini an bado ni Juan. | These are Juan's clothes. | This is Juan's clothes. | Other (lexical / meaning) | wrong word: 'this is' instead of 'these are' |
| 13 | Masiram an mantika digdi. | The cooking oil here is delicious. | The coconut here is delicious. | Other (lexical / meaning) | wrong word: 'coconut' instead of 'cooking oil' |
| 14 | Mabakar kita ning mantika sa palengke. | Let's buy cooking oil at the market. | Let's buy coconuts at the market. | Other (lexical / meaning) | wrong word: 'coconuts' instead of 'cooking oil' |
| 15 | Sain an kurasmag? | Where is the cat? | Where is the egg? | Other (lexical / meaning) | wrong word: 'egg' instead of 'cat' |
| 16 | Magkanta kita sa banggi. | Let's sing at night. | Let's sing at noon. | Other (lexical / meaning) | wrong word: 'noon' instead of 'night' |
| 17 | Mahali kita ta malipot. | Let's leave because it's cold. | Let's sit down because it's cold. | Other (lexical / meaning) | wrong word: 'sit down' instead of 'leave' |
| 18 | Sain an ido? | Where is the dog? | Where is the egg? | Other (lexical / meaning) | wrong word: 'egg' instead of 'dog' |
| 19 | Dakol an isda sa dagat. | There are many fish in the sea. | There are many fish at sea. | Other (lexical / meaning) | wrong word: 'at' instead of 'in the' |
| 20 | Mainit an buhangin ngunyan. | The sand is hot now. | The wind is hot now. | Other (lexical / meaning) | wrong word: 'wind' instead of 'sand'; source word(s) unseen in training: buhangin |
| 21 | Mae na kitang baboy. | We have no more pork. | We have no more pigs. | Other (lexical / meaning) | wrong word: 'pigs' instead of 'pork' |
| 22 | Magbasa kita ning libro aban aban. | Let's read a book later. | Let's read this book later. | Other (lexical / meaning) | wrong word: 'this' instead of 'a'; source word(s) unseen in training: magbasa |
| 23 | Mahadlok ako sa ido. | I'm afraid of the dog. | I'm afraid of the egg. | Other (lexical / meaning) | wrong word: 'egg' instead of 'dog' |
| 24 | Dakol kurasmag sa bukid. | There are many cats at the field. | There are many young coconuts at the field. | Other (lexical / meaning) | wrong word: 'young coconuts' instead of 'cats' |
| 25 | Dakol kurasmag sa tindahan. | There are many cats at the store. | There are many young coconuts at the store. | Other (lexical / meaning) | wrong word: 'young coconuts' instead of 'cats' |
| 26 | Dakol kurasmag sa baybayon. | There are many cats at the beach. | There are many snakes at the beach. | Other (lexical / meaning) | wrong word: 'snakes' instead of 'cats' |
| 27 | Malipot an tubig sa dagat. | The water in the sea is cold. | The water at the sea is cold. | Other (lexical / meaning) | wrong word: 'at' instead of 'in' |
| 28 | Magbasa kita ning libro sa banggi. | Let's read a book at night. | Let's read this book at night. | Other (lexical / meaning) | wrong word: 'this' instead of 'a'; source word(s) unseen in training: magbasa |
| 29 | Ikan akong sarong kurasmag. | I have one cat. | I have one catcher. | Other (lexical / meaning) | wrong word: 'catcher' instead of 'cat' |
| 30 | Magbasa kita ning libro sa aga. | Let's read a book in the morning. | Let's read this book in the morning. | Other (lexical / meaning) | wrong word: 'this' instead of 'a'; source word(s) unseen in training: magbasa |
| 31 | Magbasa kita ning libro sa hapon. | Let's read a book in the afternoon. | Let's read this book in the afternoon. | Other (lexical / meaning) | wrong word: 'this' instead of 'a'; source word(s) unseen in training: magbasa, hapon |
| 32 | Ikan akong sarong saging. | I have one banana. | I have one bananas. | Morphological / Prefix | 'bananas' instead of 'banana' |
| 33 | Mae na kitang manok. | We have no more chicken. | We have no more chickens. | Morphological / Prefix | 'chickens' instead of 'chicken' |
