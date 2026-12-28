// Tells which hand plays each piano note, off the page's thread: Orfeo's rules,
// then its trained model, which reads the notes again.
//   page → { id, notes }  notes ({ start, end, pitch }) sorted by start, then pitch
//   ←      { id, hands }  "L" or "R" for each
import weights from "../vendor/orfeo-hands.js";
import { handModel } from "./hands-model.js";
import { handsByRules } from "./hands-rules.js";

const read = handModel(weights);

onmessage = ({ data: { id, notes } }) => {
  if (handsByRules(notes)) read(notes);
  postMessage({ id, hands: notes.map((n) => n.hand) });
};
