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
import AdolescentModule, { moduleMeta as adolescentMeta } from './adolescent';

export const MODULES = [
  { ...telehealthMeta, component: TelehealthModule, status: 'live' },
  { ...adolescentMeta, component: AdolescentModule, status: 'live' },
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
