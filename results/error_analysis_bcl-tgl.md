# Error analysis - bcl-tgl (16 mistranslated test sentences, fine-tuned model)

Category source: `category` (rule-based first pass - review by hand!)

## Count per category (report 5.3)

| Category | Count | Share |
|---|---|---|
| Other (lexical / meaning) | 8 | 50% |
| Morphological / Prefix | 8 | 50% |

## Table A1 - complete error analysis log (Appendix A)

| No. | Source sentence | Reference translation | System output | Error category | Note |
|---|---|---|---|---|---|
| 1 | Marhay man ako. | Mabuti naman ako. | Maganda ako. | Other (lexical / meaning) | wrong word: 'maganda' instead of 'mabuti naman'; source word(s) unseen in training: man |
| 2 | Magbasa kita ning libro sa banggi. | Magbasa tayo ng libro sa gabi. | Basahin natin ang libro kagabi. | Morphological / Prefix | 'kagabi' instead of 'gabi'; source word(s) unseen in training: magbasa |
| 3 | Maogma ako na makita ka. | Masaya akong makita ka. | Masaya ako dahil nakikita kita. | Morphological / Prefix | 'ako' instead of 'akong'; source word(s) unseen in training: makita |
| 4 | Magbasa kita ning libro aban aban. | Magbasa tayo ng libro mamaya. | Basahin natin ang libro mamaya. | Other (lexical / meaning) | wrong word: 'basahin natin ang' instead of 'magbasa tayo ng'; source word(s) unseen in training: magbasa |
| 5 | Magbasa kita ning libro sa aga. | Magbasa tayo ng libro sa umaga. | Basahin natin ang libro sa umaga. | Other (lexical / meaning) | wrong word: 'basahin natin ang' instead of 'magbasa tayo ng'; source word(s) unseen in training: magbasa |
| 6 | Magbasa kita ning libro sa hapon. | Magbasa tayo ng libro sa hapon. | Basahin natin ang libro sa hapon. | Other (lexical / meaning) | wrong word: 'basahin natin ang' instead of 'magbasa tayo ng'; source word(s) unseen in training: magbasa, hapon |
| 7 | Mae na kitang isda. | Wala na tayong isda. | Wala na tayong ulam. | Other (lexical / meaning) | wrong word: 'ulam' instead of 'isda' |
| 8 | Lutuon mo daw an isda. | Lutuin mo nga ang isda. | Lutuin mo nga ang ulam. | Other (lexical / meaning) | wrong word: 'ulam' instead of 'isda' |
| 9 | Malipot an tubig sa dagat. | Malamig ang tubig sa dagat. | Masakit ang tubig sa dagat. | Other (lexical / meaning) | wrong word: 'masakit' instead of 'malamig' |
| 10 | Mabakar kita ning isda sa palengke. | Bibili tayo ng isda sa palengke. | Bibili tayo ng ulam sa palengke. | Other (lexical / meaning) | wrong word: 'ulam' instead of 'isda' |
| 11 | Nagdadaragan an kurasmag. | Tumatakbo ang pusa. | Tumakbo ang pusa. | Morphological / Prefix | 'tumakbo' instead of 'tumatakbo' |
| 12 | Ikan misa ngunyan na aga. | May misa ngayong umaga. | May misa ngayon umaga. | Morphological / Prefix | 'ngayon' instead of 'ngayong'; source word(s) unseen in training: misa |
| 13 | Nagdadaragan an manok. | Tumatakbo ang manok. | Tumakbo ang manok. | Morphological / Prefix | 'tumakbo' instead of 'tumatakbo' |
| 14 | Nagdadaragan an baboy. | Tumatakbo ang baboy. | Tumakbo ang baboy. | Morphological / Prefix | 'tumakbo' instead of 'tumatakbo' |
| 15 | Nagdadaragan an kalabaw. | Tumatakbo ang kalabaw. | Tumakbo ang kalabaw. | Morphological / Prefix | 'tumakbo' instead of 'tumatakbo' |
| 16 | Mabakar kita ning asukar sa palengke. | Bibili tayo ng asukal sa palengke. | Bibili tayo ng asukar sa palengke. | Morphological / Prefix | 'asukar' instead of 'asukal'; source word(s) unseen in training: asukar |
