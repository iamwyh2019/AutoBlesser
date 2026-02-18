const PHRASE = 'Bless you!';

export function unlockSpeech() {
  const utterance = new SpeechSynthesisUtterance('');
  speechSynthesis.speak(utterance);
}

export function sayBlessYou() {
  const utterance = new SpeechSynthesisUtterance(PHRASE);
  utterance.rate = 1.0;
  utterance.pitch = 1.1;
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
  return PHRASE;
}
