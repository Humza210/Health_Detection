/**
 * Adolescent — module 3 of the Tessera platform.
 *
 * Multimodal screening for high-school students. Counselor-facilitated
 * (live, face + voice) in Phase A; self-serve student flow is planned
 * for a follow-up release.
 */
import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';

import ScreeningsList from './pages/ScreeningsList';
import ScreeningNew from './pages/ScreeningNew';
import ScreeningDetail from './pages/ScreeningDetail';

export const moduleMeta = {
  id: 'adolescent',
  name: 'Adolescent',
  tagline:
    'Multimodal facial + voice screening for high-school students.',
  description:
    'Counselor-facilitated screening for social anxiety, school stress, '
    + 'low mood, withdrawal, irritability, sleep distress, peer conflict, '
    + 'and somatic signals. Per-construct scores, crisis routing, suggested '
    + 'follow-up scales, and optional self-guided coping exercises. '
    + 'Phase A scaffold — face/voice models stubbed pending Phase B '
    + '(CNN + LSTM, from-scratch).',
  audience: 'School counselors and adolescent mental-health providers',
  path: '/adolescent',
  routes: [
    { path: 'screenings', label: 'Screenings', primary: true },
  ],
};

export default function AdolescentModule() {
  return (
    <Routes>
      <Route index element={<Navigate to="screenings" replace />} />
      <Route path="screenings" element={<ScreeningsList />} />
      <Route path="screenings/new" element={<ScreeningNew />} />
      <Route path="screenings/:id" element={<ScreeningDetail />} />
    </Routes>
  );
}
