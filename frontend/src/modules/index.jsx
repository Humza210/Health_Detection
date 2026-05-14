/**
 * Module registry for the Tessera platform shell.
 *
 * The shell (App.jsx) reads this list to:
 *   - mount each module at its declared `path`
 *   - render the header nav + module-switcher
 *   - render the Modules landing page
 *
 * Adding a new module is one line: import it and append the entry.
 */
import TelehealthModule, { moduleMeta as telehealthMeta } from './telehealth';

export const MODULES = [
  { ...telehealthMeta, component: TelehealthModule, status: 'live' },
  // Slot reserved for upcoming modules — keep entries here so the
  // landing page can show "coming soon" tiles.
  {
    id: 'adolescent',
    name: 'Adolescent',
    tagline:
      'Detecting facial and vocal signals of stress, anxiety, and isolation '
      + 'in high-school students.',
    description:
      'A multimodal model — facial-expression CNN + voice-paralinguistic '
      + 'LSTM — built from scratch to surface what adolescents are dealing '
      + 'with: social anxiety, school stress, withdrawal, peer-conflict '
      + 'patterns. School-counselor facing; consent + FERPA-aware.',
    audience: 'School counselors and adolescent mental-health providers',
    path: '/adolescent',
    status: 'planned',
  },
  {
    id: 'eeg_adhd',
    name: 'Cortex (EEG · ADHD)',
    tagline: 'EEG-based ADHD screening and brain-abnormality detection.',
    description:
      'Time-series signal processing + CNN/RNN over EEG epochs for '
      + 'attention-deficit screening and abnormality flagging.',
    audience: 'Neurodevelopmental clinicians, research labs',
    path: '/cortex',
    status: 'planned',
  },
];

export function findModule(id) {
  return MODULES.find((m) => m.id === id) || null;
}
