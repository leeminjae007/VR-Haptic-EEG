function preprocess_eeg(inputDir, outputDir, artifactClasses, initialASR, finalASR)
% PREPROCESS_EEG  Reconstruct the reported preprocessing steps with EEGLAB.
% See README.md before use. The original ASR options and exact ICLabel
% class mask are not encoded in the cleaned SET files. Specify them here.
arguments
    inputDir (1,1) string
    outputDir (1,1) string
    artifactClasses (1,:) string
    initialASR cell = {}
    finalASR cell = {}
end
assert(isfolder(inputDir), 'Input directory does not exist.');
assert(~isfolder(outputDir), 'Choose a fresh output directory.');
assert(~isempty(artifactClasses), 'Specify ICLabel artifact categories.');
files = dir(fullfile(inputDir, 'subject_*_8.set'));
assert(~isempty(files), 'No task-8 SET files found.');
mkdir(outputDir);
for i = 1:numel(files)
    [~, stem] = fileparts(files(i).name);
    assert(~isempty(regexp(stem, '^subject_[A-Za-z0-9-]+_[1-4]_8$', 'once')), ...
        'Unexpected filename.');
    EEG = pop_loadset('filename', files(i).name, 'filepath', char(inputDir));
    assert(EEG.srate == 300 && EEG.trials == 1 && EEG.nbchan == 21, ...
        'Expected continuous 21-channel EEG at 300 Hz.');
    EEG = pop_select(EEG, 'nochannel', {'A1', 'A2'});
    montage = EEG.chanlocs;
    assert(EEG.nbchan == 19, 'Expected 19 scalp channels.');
    EEG = pop_cleanline(EEG, 'Bandwidth', 2, 'LineFrequencies', 60, ...
        'SignalType', 'Channels', 'ChanCompIndices', 1:EEG.nbchan);
    EEG = pop_eegfiltnew(EEG, 0.5, 50);
    EEG = pop_clean_rawdata(EEG, 'FlatlineCriterion', 5, ...
        'ChannelCriterion', 0.8, 'LineNoiseCriterion', 4, ...
        'BurstCriterion', 'off', 'WindowCriterion', 'off');
    removed = 19 - EEG.nbchan;

    % ICA training uses a temporary copy. Retain the continuous data for
    % the projection. The plugin's other ASR options can be supplied above.
    keepChannels = {'FlatlineCriterion', 'off', 'ChannelCriterion', 'off', ...
        'LineNoiseCriterion', 'off'};
    initialLog = evalc(['training = clean_artifacts(EEG, keepChannels{:}, ' ...
        '''BurstRejection'', ''on'', initialASR{:});']);
    assert(isequal({training.chanlocs.labels}, {EEG.chanlocs.labels}), ...
        'ICA training and continuous data have different channel orders.');
    training = pop_runica(training, 'icatype', 'runica', 'extended', 1);
    training = pop_iclabel(training, 'default');
    label = training.etc.ic_classification.ICLabel;
    [found, indices] = ismember(lower(artifactClasses), lower(string(label.classes)));
    assert(all(found) && ~any(strcmpi(artifactClasses, 'Brain')), ...
        'Unrecognized or non-artifact ICLabel category.');
    rejected = find(any(label.classifications(:, indices) >= 0.70, 2));
    % Recorded processing order: restore montage and re-reference the
    % continuous signal before projecting out the selected ICA components.
    if removed > 0
        EEG = pop_interp(EEG, montage, 'spherical');
    end
    EEG = pop_reref(EEG, []);
    trainingChannels = {training.chanlocs(training.icachansind).labels};
    [found, mapping] = ismember(trainingChannels, {EEG.chanlocs.labels});
    assert(all(found), 'ICA channels do not match the restored montage.');
    EEG.icaweights = training.icaweights;
    EEG.icasphere = training.icasphere;
    EEG.icawinv = training.icawinv;
    EEG.icachansind = mapping;
    EEG.icaact = [];
    EEG = eeg_checkset(EEG, 'ica');
    if ~isempty(rejected)
        EEG = pop_subcomp(EEG, rejected, 0);
    end
    n = EEG.pnts;
    finalLog = evalc(['EEG = clean_artifacts(EEG, keepChannels{:}, ' ...
        '''BurstRejection'', ''off'', ''WindowCriterion'', ''off'', finalASR{:});']);
    assert(EEG.pnts == n && isequal({EEG.chanlocs.labels}, {montage.labels}), ...
        'The final pass must preserve all samples and channel order.');
    pop_saveset(EEG, 'filepath', char(outputDir), 'filename', files(i).name, ...
        'savemode', 'twofiles', 'version', '7.3');
    write_log(fullfile(outputDir, [stem '_log.txt']), removed, ...
        size(training.icaweights, 1), numel(rejected), initialLog, finalLog);
    fprintf('Preprocessed %d of %d recordings.\n', i, numel(files));
end
end

function write_log(path, removed, nIC, nRejected, initialLog, finalLog)
% Write only measured values. Missing ASR messages require review.
fid = fopen(path, 'w', 'n', 'UTF-8');
assert(fid ~= -1, 'Cannot write QC log.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'Removing %d channel(s)...\n', removed);
fprintf(fid, 'Finding %d ICA components\n', nIC);
fprintf(fid, 'Computing projection and removing %d components\n', nRejected);
for text = {initialLog, finalLog}
    lines = regexp(text{1}, '(?m)^\s*Keeping\s+[\d.]+%[^\r\n]*', 'match');
    if isempty(lines)
        fprintf(fid, 'ASR percentage unavailable\n');
    else
        fprintf(fid, '%s\n', lines{:});
    end
end
end
