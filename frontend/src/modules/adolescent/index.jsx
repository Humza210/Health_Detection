/**
 * Adolescent — module 3 of the Tessera platform.
 *
 * Multimodal screening for high-school students. Counselor-facilitated
 * (live, face + voice). Age-gated to 13-18 via the from-scratch face-
 * age estimator.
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
    + 'and somatic signals. From-scratch face and voice CNNs, age-gated '
    + 'to 13-18 to keep the model in its trained distribution. Per-construct '
    + 'scores, crisis routing, suggested follow-up scales, and optional '
    + 'self-guided coping exercises.',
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
