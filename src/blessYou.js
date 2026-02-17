const PHRASES = [
  'Bless you!',
  'Gesundheit!',
  'Salud!',
  'God bless you!',
  'A vos souhaits!',
  'Prosit!',
];

export function unlockSpeech() {
  const utterance = new SpeechSynthesisUtterance('');
  speechSynthesis.speak(utterance);
}

export function sayBlessYou() {
  const phrase = PHRASES[Math.floor(Math.random() * PHRASES.length)];
  const utterance = new SpeechSynthesisUtterance(phrase);
  utterance.rate = 1.0;
  utterance.pitch = 1.1;
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
  return phrase;
}
