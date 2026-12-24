"""Handler for multi-region spiking data, stores session metadata and computes quantities such as firing rate per region"""

import platformdirs
import pathlib
import numpy as np
import re
import fmatoolbox.analysis
import fmatoolbox.data
import fmatoolbox.intervals
import warnings
import xml.etree.ElementTree
from os import PathLike
from collections.abc import Iterable
from typing import Literal


class Session:
    """loads session data and metadata, allows to compute quantities such as firing rates"""

    def __init__(self, session:str|PathLike[str], epochs=None, states=None, events=None, groups=None, regions=None,
                 spikes:bool=True, reload:bool=False, anat_file=None, lfp_anat=None):
        """Session object constructor

        Args:
            session:        path to session's .xml file
            epochs:         (:,) string = None, session epochs to load from <basename>.cat.evt file
            states:         (:,) string = None, behavioral states to load (they correspond to extensions of files to load)
            events:         (:,) string = None, additional events to load (they correspond to extensions of files to load)
            groups:         electrode groups to load (e.g., probe shanks), default is all
            regions:        (:,) string = None, regions to load (default is all), ignores regions not found in data
            spikes:         bool = True, load spikes (False allows to access events without costly spike loading)
            reload:         bool = False, load spikes from original files, bypassing Regions/<basename>_spikes.npz backup
            anat_file:      file = None, anatomy file mapping .clu files to brain regions DESCRIBE
            lfp_anat:       file = None, anatomy file mapping elecrode groups from .xml file to brain regions DESCRIBE
        """

        session = pathlib.Path(session)
        self.session = session.parent
        self.basename = session.stem
        self.rat = self.basename[3:6]

        # 1. load events
        def to_list(s): return [s] if isinstance(s, str) else list(s)
        self.all_epochs = epochs is None # True if user did not restrict to some recording epochs
        if states is None: states = []
        states = to_list(states)
        if events is None: events = []
        events = to_list(events)
        if epochs is not None: epochs = to_list(epochs)
        loaded_events, epoch_names = fmatoolbox.data.loadEvents(session, extra=states+events)
        states = [s.rsplit('/',1)[-1] for s in states] # remove everything before '/' in every event
        events = [e.rsplit('/',1)[-1] for e in events]

        # 2. assign session epochs
        matches = self._matchEvents(epoch_names, epochs)[0] if epochs else epoch_names
        self.epochs = {m: np.stack((loaded_events[m]['beginning'],loaded_events[m]['end']),axis=1) for m in matches}
        if not self.all_epochs and len(self.epochs) == 0:
            raise ValueError(f'none of {epochs} was found')
        epoch_intervals = np.concatenate(list(self.epochs.values())) if self.epochs else np.empty((0,2))

        # 3. assign states
        self.states = {s: np.stack((loaded_events[s]['col0'],loaded_events[s]['col1']),axis=1) for s in states}
        if self.epochs:
            # restrict states to session epochs
            self.states = {s: fmatoolbox.intervals.restrict(self.states[s],epoch_intervals) for s in self.states}
            # build special states 'all' and 'other'
            self.states['all'] = np.array([[self.epochs[list(self.epochs)[0]][0,0],self.epochs[list(self.epochs)[-1]][-1,-1]]])
            self.states['other'] = self.states['all']
            for name in states:
                self.states['other'] = fmatoolbox.intervals.subtractIntervals(self.states['other'],self.states[name])

        # 4. assign events
        self.events = {}
        for name in loaded_events:
            if name not in epoch_names and name not in states:
                e = loaded_events[name]

                attributes = list(e.keys())
                if 'timestamps' in attributes:
                    e['intervals'] = e['timestamps']
                    e.pop('timestamps')
                else:
                    if name in ['ripples','spindles']:
                        # special reordering for ripples and spindles
                        end = np.intersect1d(attributes,['col2','end','stop'])[0]
                        if 'col1' in attributes:
                            e['peak'] = e['col1']
                            e.pop('col1')
                    else:
                        end = np.intersect1d(attributes,['col1','end','stop'])[0]
                    start = np.intersect1d(attributes,['col0','beginning','start'])[0]
                    e['intervals'] = np.stack((e[start],e[end]),axis=1)
                    e.pop(start)
                    e.pop(end)

                # restrict to session epochs
                if not self.all_epochs:
                    _, valid = fmatoolbox.intervals.restrict(e['intervals'],epoch_intervals,s_ind=True)
                    e = {k: v[valid] for k, v in e.items() if len(v) == len(valid)}

                self.events[name] = e

        # 5. parse xml
        self._channels, self._groups, self.anat = fmatoolbox.data.parse_xml(session) # groups are NeuroSuite's spikeGroups
        found_regs = list(set(self.anat["groups"].keys()) & set(self.anat["units"].keys()))
        if regions is not None:
            regions = to_list(regions)
            found_regs = [r for r in regions if r in found_regs]
            self.anat["groups"] = {r: v for r, v in self.anat["groups"].items() if r in found_regs}
            self.anat["units"] = {r: v for r, v in self.anat["units"].items() if r in found_regs}
        self.regions = found_regs

        # 6. spikes
        self._spikes = fmatoolbox.data.load_spikesNEW(session, output="groups", reload=reload) if spikes else {}
        for g in self._groups:
            self._spikes.setdefault(g, {"spikes": np.empty((0,2)), "units": np.empty(0), "mua": np.empty((0,2))})
        # keep requested regions
        if regions is not None:
            valid_groups = [g for lst in self.anat["units"].values() for g in lst]
            self._groups = [g for g in self._groups if g in valid_groups]
            self._spikes = {g: v for g, v in self._spikes.items() if g in valid_groups}
        # restrict spikes to session epochs
        if not self.all_epochs:
            for g in self._spikes:
                self._spikes[g]['spikes'] = fmatoolbox.intervals.restrict(self._spikes[g]['spikes'], epoch_intervals)
                if 'mua' in self._spikes[g]:
                    self._spikes[g]['mua'] = fmatoolbox.intervals.restrict(self._spikes[g]['mua'], epoch_intervals)

        return


    ## validation functions ##

    def _has(self, groups=None, regs=None, exclusive:bool=None):
        """validate that spikes groups and regions exist in Session object

        Args:
            groups:     spike groups (1-based) to validate
            regs:       brain regions to validate
            exclusive:  if True, make default `groups` (or `regs`) [None] when the other is provided,
                        otherwise they are all groups and all regions, respectively

        Returns:
            groups:   unique `groups`, preserving order, see `exclusive` for default
            regs:     unique `regs`, preserving order, see `exclusive` for default
        """

        groups = np.array(groups, ndmin=1).ravel()
        if isinstance(regs, str): regs = [regs]
        regs = np.asarray(regs).ravel()

        # default: all groups
        if np.all(groups == None):
            if exclusive and np.any(regs != None):
                groups = np.array([None])
            else:
                groups = self._groups.copy()
        # unique groups, preserving order
        else:
            if not np.isin(groups, self._groups).all():
                raise ValueError('unrecognized group')
            _, idx = np.unique(groups, return_index=True)
            groups = groups[np.sort(idx)]

        # default: all regions
        if np.all(regs == None):
            if exclusive and np.any(groups != None):
                regs = np.array([None])
            else:
                regs = self.regions.copy()
        # unique regions, preserving order
        else:
            if not np.isin(regs, self.regions).all():
                raise ValueError('unrecognized region')
            _, idx = np.unique(regs, return_index=True)
            regs = regs[np.sort(idx)]

        return groups, regs


    def _checkIDs(self,regs=None,e_groups=None,exclusive=True):
        # validate that regions and electrode groups exist in Session object
        #
        # arguments:
        #     regs         (:) string = None, brain regions, see 'exclusive' for default value
        #     e_groups     (:) int = None, electrode groups, see 'exclusive' for default value
        #     exclusive    bool = True, make default 'regs' (or 'e_groups') [None] when 'e_groups' (or 'regs') is provided,
        #                  otherwise they are all regions and all electrode groups, respectively
        #
        # output:
        #     regs        (:) string, unique regs (preserving order)
        #     e_groups    (:) int, unique electrode groups (preserving order)
        #     states      (:) string, unique states (preserving order)

        regs = np.asarray(regs)
        e_groups = np.asarray(e_groups)


        # default: all regions
        if np.all(regs == None):
            if exclusive and np.any(e_groups != None):
                regs = np.array([None])
            else:
                regs = self.ids
        else:
        # return unique regs
            regs = np.array(regs).flatten()
            if not np.isin(regs,self.ids).all():
                raise ValueError('unrecognized region')
            _, idx = np.unique(regs,return_index=True)
            regs = regs[np.sort(idx)]

        # default: all electrode groups
        all_e_groups = [list(self.region[r]['e_group'].keys()) for r in self.ids if 'e_group' in self.region[r]]
        if len(all_e_groups): all_e_groups = np.concatenate(all_e_groups)
        if np.all(e_groups == None):
            if exclusive and np.any(regs != None):
                e_groups = np.array([None])
            else:
                e_groups = all_e_groups
        else:
            e_groups = np.array(e_groups).flatten()
            if not np.isin(e_groups,all_e_groups).all():
                raise ValueError('unrecognized electrode group')
            _, idx = np.unique(e_groups,return_index=True)
            e_groups = e_groups[np.sort(idx)]

        return regs, e_groups


    def _matchEvents(self,events,patterns):

        matches = []
        negations = []
        for pattern in patterns:

            # assess whether events are to be subtracted
            pattern = str(pattern)
            neg = pattern[0] == '/'
            if neg:
                pattern = pattern[1:]

            m = re.fullmatch(r"(.*)#(\d+(?:,\d+)*)", pattern) # look for #
            if m:
                # take match indexed by 'idx': digits after '#' (or none)
                pat, idx = m.groups()
                idx = [int(i) for i in idx.split(",")]
                match = [e for e in events if re.fullmatch(pat,e)]
                for i in idx:
                    if 0 <= i < len(match):
                        matches.append(match[i])
                        negations.append(neg)
            else:
                # usual regexp
                for e in events:
                    if re.fullmatch(pattern,e):
                        matches.append(e)
                        negations.append(neg)

        return matches, negations

    ## getters with minimal processing ##

    def eventIntervals(self, events=None, epsilon:float=None, duration:float=None):
        """get [start, stop] intervals (s) for combination of events

        to compute 'intervals':
            1. intervals corresponding to names from each list inside 'events' are united, yielding n interval sets
            2. output is intersection between these n sets
          e.g., events = [['rem','sws'],['sleep1']]
            1. 'rem' and 'sws' intervals are united into [a], 'sleep1' is unchanged, [b]
            2. intersection between [a] and [b] is the output

        special conventions:
            1) event names are interpreted as regular expressions and searched with re.fullmatch
            2) if a name ends in # followed by digits, they are interpreted as the index of the match to keep
            3) if a name starts with /, it is subtracted instead of united at step 1.
          e.g., 'sleep.*' matches all sleep events, 'sleep.*2' matches the third sleep event (if present),
            [['sleep1','/sws']] yields the intervals of 'sleep1' without 'sws'

        arguments:
            events       (n,) list of (:,) string, each element is a list of events;
            epsilon      float = 0, intervals with bounds closer than 'epsilon' are consolidated
            duration     float = 0, trim 'intervals' so that it has given total duration, if negative,
                         duration is counted from the end and intervals are trimmed rightwards

        output:
            intervals    (:,2) double, each row is a [start, stop] interval (s)
        """

        # 1. default output
        if events is None:
            return np.concatenate(list(self.epochs.values())) if self.epochs else np.full((1,2),np.nan)

        # 2. numeric intervals
        try:
            intervals = np.array(events,ndmin=2,dtype=float)
            return intervals
        except ValueError:
            pass

        # 3. list of lists of event names

        # promote single string to 2d array
        if isinstance(events,str):
            events = np.array(events,ndmin=2)

        intervals = []
        for ev in events:
            # 1. union of all intervals in ev
            ev = np.asarray(ev)
            if ev.ndim == 0:
                raise ValueError("'events' must be like a list of lists of strings")

            union = []
            subtraction = []
            for match, negation in zip(*self._matchEvents(self.epochs,ev)):
                m = self.epochs[match][:,:2]
                subtraction.append(m) if negation else union.append(m)
            for match, negation in zip(*self._matchEvents(self.states,ev)):
                m = self.states[match][:,:2]
                subtraction.append(m) if negation else union.append(m)
            for match, negation in zip(*self._matchEvents(self.events,ev)):
                m = self.events[match]['intervals'][:,:2]
                subtraction.append(m) if negation else union.append(m)

            if len(union) == 0 and len(subtraction) == 0:
                raise ValueError(f'None of the following was found: {ev}')
            union = fmatoolbox.intervals.consolidate(np.concatenate(union),eps=epsilon) if len(union) else np.empty((0,2))
            subtraction = fmatoolbox.intervals.consolidate(np.concatenate(subtraction),eps=epsilon) if len(subtraction) else np.empty((0,2))
            intervals.append(fmatoolbox.intervals.subtractIntervals(union,subtraction))

        # 2. intersection across different evs
        intervals = fmatoolbox.intervals.intersectIntervals(intervals)
        if duration is not None and duration != 0:
            intervals = fmatoolbox.intervals.trim(intervals,duration=duration,fast=True,eps=epsilon)

        return intervals


    def eventInfo(self,event,attribute):
        # get event information, corresponding to a field of the event dictionary
        #
        # arguments:
        #     event    string, event about which to get information
        #
        # output:
        #     info     (:,:) float, event information, each row corresponds to an instance of the event

        if event not in self.events:
            raise ValueError(f'Unable to find event {event}')

        if attribute not in self.events[event]:
            if attribute == 'start':
                return self.events[event]['intervals'][:,0]
            elif attribute == 'stop':
                return self.events[event]['intervals'][:,1]
            else:
                raise ValueError(f'{event} has no attribute {attribute}, valid attributes are: ' + ', '.join(self.events[event].keys()))

        return self.events[event][attribute]


    def groups(self, regs=None, type:str=None):
        """get pooled groups for given regions, either electrode groups or spike groups
        MAKE POSSIBLE WHEN ANAT NOT LOADED and regs=None
        
        Args:
            regs:      regions to fetch groups for, default all regions
            type:      either "groups" (default) or "spike_groups"
        
        Returns:
            groups:    1d array of groups, 1-based
        """

        _, regs = self._has(regs=regs)
        if type is None: type = "groups"
        if type not in ("groups","spike_groups"):
            raise ValueError(f"type must be either 'groups' or 'spike_groups', not {type}")
        if type == "spike_groups": type = "units"
        return np.concatenate([self.anat[type][r] for r in regs])
    

    def channels(self, groups=None, regs=None):
        """get pooled recording channels for electrode groups and/or regions
        
        Args:
            groups:    electrode groups (starting at 1) to fetch channels for, default is all groups
            regs:      regions to fetch channels for, default is none if `groups` is given, otherwise all regions
        
        Returns:
            channels:  pooled array of channels, 0-based, order is preserved
        """

        groups, regs = self._has(groups=groups, regs=regs, exclusive=True)
        channels = []
        if np.all(groups != None):
            channels = [self._channels[g-1] for g in groups]
        if np.all(regs != None):
            for r in regs:
                channels.extend([self._channels[g-1] for g in self.anat["groups"][r]])
        
        return np.concatenate(channels) if len (channels) else np.array([])


    def units(self, regs=None, e_groups=None, return_reg:bool=None):
        """get pooled list of units from a list of regions

        Args:
            regs:         regions to fetch units for, default is all regions
            e_groups:     electrode groups (starting at 1) to fetch units for, default is none
            return_reg:   if True, also return list of regions per unit

        Returns:
            units:        array of unit ids belonging to any of `regs` or `e_groups`, input order is preserved
            reg:          array of region ids for each element of `units` (optional)
        """

        regs, e_groups, _ = self._checkIDs(regs=regs, e_groups=e_groups)

        units = []; unit_reg = []
        if np.any(regs != [None]):
            for r in regs:
                # validate spikes
                if 'e_group' not in self.region[r]:
                    raise ValueError('spikes were not loaded')
                u = np.sort(np.concatenate(list(self.region[r]['e_group'].values())))
                units.extend(u)
                unit_reg.extend(np.full(len(u), r))

        if np.any(e_groups != [None]):
            for g in e_groups:
                for r in self.ids:
                    # validate spikes
                    if 'e_group' not in self.region[r]:
                        raise ValueError('spikes were not loaded')
                    if g in self.region[r]['e_group']:
                        u = self.region[r]['e_group'][g]
                        units.extend(u)
                        unit_reg.extend(np.full(len(u), r))
        units = np.array(units); unit_reg = np.array(unit_reg)

        if return_reg:
            return units, unit_reg
        return units


    def spikes(self, regs=None, e_groups=None, when=None, shift:bool=False):
        '''
        get pooled spikes samples for a list regions
        NOTE: explain that the f returns spikes coming form union of 'regs' and 'e_groups'

        arguments:
            regs        (:,) string = None, regions to fetch spikes for, default is all regions
            e_groups    (:,) int = None, electrode groups (starting at 1) to fetch spikes for, default is none
            when        DESCRIBE, same input as eventIntervals
            shift       bool = False, shift epochs together in time after filtering by 'when'

        output:
            spikes      (:,2) float, each row is [spike time (s), unit id], time sorted
        '''

        regs, e_groups, _ = self._checkIDs(regs=regs, e_groups=e_groups)

        spikes = []
        e_group_units = self.units(e_groups=e_groups)
        for r in self.ids:
            if r in regs:
                spikes.append(self.region[r]['spikes'])
            elif np.any(e_groups != [None]):
                s = self.region[r]['spikes']
                spikes.append(s[np.isin(s[:,1],e_group_units),:])

        spikes = np.concatenate(spikes)
        # restrict to 'when'
        if when is not None:
            spikes = fmatoolbox.intervals.restrict(spikes,self.eventIntervals(when),shift=shift)
        # sort by time
        spikes = spikes[spikes[:,0].argsort()]

        return spikes


    def mua(self, regs=None, e_groups=None, clusters:bool=None, when=None, shift:bool=None):
        """get pooled MUA samples for a list regions
        NOTE: explain that the f returns spikes coming form union of 'regs' and 'e_groups'

        Args:
            regs:      (:,) string = None, regions to fetch MUA for, default is all regions
            e_groups:  (:,) int = None, electrode groups (starting at 1) to fetch MUA for, default is none
            clusters:  if True, also return clustered spikes together with MUA, default is only MUA
            when:      DESCRIBE, same input as eventIntervals
            shift:     if True, shift epochs together in time after filtering by `when`

        Returns:
            mua:       (:,2) float, each row is [spike time (s), unit id], time sorted
        """

        regs, e_groups, _ = self._checkIDs(regs=regs, e_groups=e_groups)

        def remap_ids(spk, group):
            # build flat key, value pairs
            keys = np.repeat(np.array(list(group.keys())), [len(v) for v in group.values()])
            vals = np.concatenate(list(group.values()))
            # sort by value to use searchsorted
            order = np.argsort(vals)
            vals = vals[order]; keys = keys[order]
            idx = np.minimum(np.searchsorted(vals,spk[:,1]), len(vals)-1) # avoid out-of-bounds
            matched = vals[idx] == spk[:,1]
            spk[matched,1] = keys[idx[matched]]
            return spk

        mua = []
        e_group_units = self.units(e_groups=e_groups)
        for r in self.ids: # per region
            if r in regs: # if r is requested, keep all
                mua.append(self.region[r]['mua'])
                if clusters:
                    # swap unit ids for groups
                    mua.append(remap_ids(self.region[r]['spikes'], self.region[r]['e_group']))
            elif np.any(e_groups != [None]): # if e_groups are requested, keep only those groups
                m = self.region[r]['mua']
                mua.append(m[np.isin(m[:,1],e_groups),:])
                if clusters:
                    spikes = self.region[r]['spikes']
                    spikes = spikes[np.isin(spikes[:,1],e_group_units),:]
                    mua.append(remap_ids(spikes, self.region[r]['e_group']))

        mua = np.concatenate(mua)
        # restrict to 'when'
        if when is not None:
            mua = fmatoolbox.intervals.restrict(mua, self.eventIntervals(when), shift=shift)
        # sort by time
        mua = mua[mua[:,0].argsort()]

        return mua


    ## functions to compute quantities ##


    def firingRate(self, regs:Iterable[str]=None, e_groups:Iterable[int]=None, mua:str=None, when=None,
                   shift:bool=None, window:float=None, step:int=None, smooth:float=None, norm:bool=None):
        """compute population firing rate (Hz) per region and / or electrode group

        Args:
            regs:       `n` brain regions to compute firing rate of, default is all regions
            e_groups:   `m` electrode groups (starting at 1) to compute firing rate of, default is none
            mua:        if given, specifies how to include MUA in computation, either:
                        - 'pool': pool clustered spikes and MUA
                        - 'separate': append an extra column per output with MUA rates only
            when:       DESCRIBE, same input as eventIntervals
            shift:      if True, shift epochs together in time after filtering by `when`
            window:     float = 0.05 s, bin size to count spikes
            step:       firing rate is computed with bins of length `window` and overlap `window/step`, default 1
                        (no overlap)
            smooth:     gaussian kernel std to smooth rate over time, default is no smoothing
            norm:       if True, normalize `rate` by number of neurons per region, yielding Hz / unit

        Returns:
            rate:       2d array, every row is [time stamp (s), firing rates for `n` regions, firing rates for `m` electrodes],
                        input order of regions and electrodes is preserved
        """

        if mua is not None: print('implement!')

        regs, e_groups, _ = self._checkIDs(regs=regs,e_groups=e_groups)
        do_restrict = when is not None
        when = self.eventIntervals(when)
        do_restrict = do_restrict and len(when) > 1

        firing_rate = []
        if np.any(regs != None):
            for r in regs:
                fr = fmatoolbox.analysis.istantaneousRate(self.spikes(regs=r)[:,0],start=np.floor(when[0,0]),stop=when[-1,1],bin=window,step=step,smooth=smooth)
                firing_rate.append(fr[:,1])
        if np.any(e_groups != None):
            for e in e_groups:
                fr = fmatoolbox.analysis.istantaneousRate(self.spikes(e_groups=e)[:,0],start=np.floor(when[0,0]),stop=when[-1,1],bin=window,step=step,smooth=smooth)
                firing_rate.append(fr[:,1])
        firing_rate = np.column_stack(firing_rate)
        time = fr[:,0]
        firing_rate = np.column_stack((time,firing_rate))

        # restrict to 'when'
        if do_restrict:
            firing_rate = fmatoolbox.intervals.restrict(firing_rate,when,shift=shift)

        # normalize
        if norm:
            with np.errstate(divide='ignore',invalid='ignore'):
                firing_rate[:,1:] /= [len(self.units(regs=r)) for r in regs if r is not None]+[len(self.units(e_groups=g)) for g in e_groups if g is not None]

        return firing_rate
    

    def unitFiringRate(self, regs:Iterable[str]=None, when=None, shift:bool=None, window:float=None, step:int=None, smooth:bool=None):
        """ get units' firing rate

        arguments:
            regs      (:,) str = None, brain regions, default is all loaded regions
            when      DESCRIBE, same input as eventIntervals
            shift     bool = False, shift epochs together in time after filtering by state
            window    float = 0.05 s, bin size to count spikes
            step      int = 1, firing rate is computed in bins of length 'window' and overlap 'window' / 'step',
                      default is no overlap
            smooth    float = None, gaussian kernel std to smooth rate over time

        output:
            rate      (:,n+1) float, every row is [time stamp, firing rates for n units]
        """

        regs, _, _ = self._checkIDs(regs=regs)
        do_restrict = when is not None
        when = self.eventIntervals(when)
        do_restrict = do_restrict and len(when) > 1

        firing_rate = []
        for j, r in enumerate(regs):
            fr = fmatoolbox.analysis.istantaneousRate(self.spikes(regs=r),start=np.floor(when[0,0]),stop=when[-1,1],bin=window,step=step,smooth=smooth,g_range=self.units(r))
            firing_rate.append(fr[:,1:])
        firing_rate = np.column_stack(firing_rate)
        time = fr[:,0]
        firing_rate = np.column_stack((time,firing_rate))

        # restrict to 'when'
        if do_restrict:
            firing_rate = fmatoolbox.intervals.restrict(firing_rate,when,shift=shift)

        return firing_rate
    

    def avalanches(self, regs=None, when=None, thresh:float=None, bin_mode:Literal['fixed','isi']=None, window:float=None, step:int=None,
                   shift:bool=None, smooth:float=None, norm:bool=None, return_fr:bool=None):
        """compute avalanches per region from population firing rate

        arguments:
            regs         (r,) str = None, brain regions, default is all loaded regions
            when         DESCRIBE, same input as eventIntervals
            thresh       float = 30, percentile to use as threshold, must be in [0,100]
            bin_mode     str, either 'fixed' or 'isi', changes how 'window' is used
            window       float = 0.05 s, bin size to count spikes; if 'isi', use 'window' * average inter-spike interval per region
            step         float = 1, firing rate is computed in windows of length 'binSize' and overlap 'binSize' / 'step',
                         default is no overlap
            shift        bool = False, shift epochs together in time after filtering by state
            smooth       float = None, gaussian kernel std to smooth rate over time before finding avalanches
            norm         bool = False, normalize by neuron number per region

        output:
            sizes        (n) float, avalanche sizes
            intervals    (n,2) float, each row is an avalanche's [start, stop] interval (s)
            size_t       (m) float, size over time, in which every avalanche is separated by a 0
            fr           (:,r+1) float, every row is [time stamp, firing rates for r regions], optional
        """

        if thresh is None: thresh = 30
        if bin_mode is None: bin_mode = 'fixed'
        regs, _, _ = self._checkIDs(regs=regs)

        size = {}
        intervals = {}
        size_t = {}
        
        # 1. bin: 'window' * average inter-spike interval
        if bin_mode == 'isi':
            if window is None: window = 1
            bin = []
            for i, r in enumerate(regs):
                isi = window * np.diff(self.spikes(regs=r,when=when,shift=True)[:,0]).mean().item()
                if not isi > 0:
                    raise ValueError(f'Average inter-spike interval could not be computed for region {r}, check that it has at least one spike in the given intervals')
                bin.append(isi)
                fr = self.firingRate(regs=r,when=when,shift=shift,window=isi,step=step,smooth=smooth,norm=norm)
                size[r], intervals[r], size_t[r] = fmatoolbox.avalanches.avalanchesFromProfile(fr[:,1],thresh,time_step=fr[1,0]-fr[0,0],t0=fr[0,0])
            out = (size, intervals, size_t, bin)

        # 2. bin: window (s)
        else:
            fr = self.firingRate(regs=regs,when=when,shift=shift,window=window,step=step,smooth=smooth,norm=norm)
            for i, r in enumerate(regs):
                size[r], intervals[r], size_t[r] = fmatoolbox.avalanches.avalanchesFromProfile(fr[:,i+1],thresh,time_step=fr[1,0]-fr[0,0],t0=fr[0,0])
            out = (size, intervals, size_t)

        if return_fr:
            return out + (fr,)
        return out