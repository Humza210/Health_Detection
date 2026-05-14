/**
 * Telehealth — module 1 of the Tessera platform.
 *
 * The platform shell (App.jsx) mounts this module at `/telehealth/*`
 * and the module owns everything below that path: its own routes,
 * its own API namespace (`/api/v1/telehealth/*` via api.telehealth),
 * its own pages and components.
 *
 * Adding a new module follows the same pattern: create
 * frontend/src/modules/<name>/index.jsx exporting a default component
 * with its own <Routes>, and a `moduleMeta` named export describing
 * how it shows up in the platform module directory.
 */
import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';

import Sessions from '../../pages/Sessions';
import SessionRecord from '../../pages/SessionRecord';
import SessionDetail from '../../pages/SessionDetail';
import Clients from '../../pages/Clients';
import ClientDetail from '../../pages/ClientDetail';
import Detect from '../../pages/Detect';

export const moduleMeta = {
  id: 'telehealth',
  name: 'Telehealth',
  tagline: 'Multimodal decision support for therapy sessions.',
  description:
    'Affect timeline, local transcription, C-SSRS risk-language scan, '
    + 'longitudinal client tracking, and AI-drafted SOAP notes for '
    + 'licensed mental-health clinicians.',
  audience: 'Licensed mental-health clinicians',
  path: '/telehealth',
  // Routes inside this module (relative to `path`). Used by the platform
  // shell to render a deep-link sidebar.
  routes: [
    { path: 'sessions', label: 'Sessions', primary: true },
    { path: 'clients', label: 'Clients' },
    { path: 'detect', label: 'Quick check' },
  ],
};

export default function TelehealthModule() {
  return (
    <Routes>
      <Route index element={<Navigate to="sessions" replace />} />
      <Route path="sessions" element={<Sessions />} />
      <Route path="sessions/new" element={<SessionRecord />} />
      <Route path="sessions/:id" element={<SessionDetail />} />
      <Route path="clients" element={<Clients />} />
      <Route path="clients/:id" element={<ClientDetail />} />
      <Route path="detect" element={<Detect />} />
    </Routes>
  );
}
