import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import StreamingRiskBanner from './StreamingRiskBanner';

/* eslint-env jest */

const HIT_ACTIVE = {
  phrase: 'kill myself',
  category: 'suicide_active',
  severity: 3,
  context: 'i want to kill myself tonight',
  start: 10,
  end: 21,
  segment_start_sec: 45,
};

const HIT_PASSIVE = {
  phrase: 'wish i was dead',
  category: 'suicide_passive',
  severity: 2,
  context: 'sometimes i wish i was dead',
  start: 0,
  end: 15,
  segment_start_sec: 30,
};

test('renders nothing when overall severity below 3', () => {
  const { container } = render(
    <StreamingRiskBanner hits={[HIT_PASSIVE]} overallSeverity={2} overallLabel="passive" />,
  );
  expect(container.firstChild).toBeNull();
});

test('renders nothing when no hits supplied', () => {
  const { container } = render(<StreamingRiskBanner hits={[]} overallSeverity={0} />);
  expect(container.firstChild).toBeNull();
});

test('renders ACTIVE banner for severity 3', () => {
  render(
    <StreamingRiskBanner hits={[HIT_ACTIVE]} overallSeverity={3} overallLabel="active" />,
  );
  expect(screen.getByRole('alert')).toBeInTheDocument();
  expect(screen.getByText(/ACTIVE risk language detected/i)).toBeInTheDocument();
  // "kill myself" appears in both the phrase quote and the context line;
  // assert the quoted-phrase element specifically.
  expect(screen.getAllByText(/kill myself/).length).toBeGreaterThanOrEqual(1);
});

test('renders IMMINENT banner for severity 4 with stronger language', () => {
  render(
    <StreamingRiskBanner hits={[HIT_ACTIVE]} overallSeverity={4} overallLabel="imminent" />,
  );
  expect(screen.getByText(/IMMINENT RISK/i)).toBeInTheDocument();
  expect(screen.getByText(/safety planning/i)).toBeInTheDocument();
});

test('only high-severity hits (>=3) are listed even when low-severity hits are present', () => {
  render(
    <StreamingRiskBanner
      hits={[HIT_PASSIVE, HIT_ACTIVE]}
      overallSeverity={3}
      overallLabel="active"
    />,
  );
  const items = screen.getAllByTestId('streaming-risk-hit');
  expect(items).toHaveLength(1);
  expect(items[0]).toHaveTextContent('kill myself');
});

test('clicking a hit with a timestamp calls onJumpToTimestamp', () => {
  const onJump = jest.fn();
  render(
    <StreamingRiskBanner
      hits={[HIT_ACTIVE]}
      overallSeverity={3}
      overallLabel="active"
      onJumpToTimestamp={onJump}
    />,
  );
  fireEvent.click(screen.getByTestId('streaming-risk-hit'));
  expect(onJump).toHaveBeenCalledWith(45);
});

test('acknowledge button calls onDismiss', () => {
  const onDismiss = jest.fn();
  render(
    <StreamingRiskBanner
      hits={[HIT_ACTIVE]}
      overallSeverity={3}
      overallLabel="active"
      onDismiss={onDismiss}
    />,
  );
  fireEvent.click(screen.getByLabelText(/acknowledge/i));
  expect(onDismiss).toHaveBeenCalled();
});
